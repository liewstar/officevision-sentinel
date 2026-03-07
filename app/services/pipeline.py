from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2

from app.algorithms.detector import build_person_detector
from app.algorithms.face_recognition import SimpleFaceRecognizer
from app.algorithms.regions import RegionManager
from app.algorithms.rules import BehaviorRuleEngine
from app.algorithms.tracker import CentroidTracker, TrackState
from app.config import ensure_runtime_dirs, load_people_config, load_yaml_config
from app.database import DatabaseManager
from app.entities import AlertRecord, PersonProfile
from app.utils.vision_draw import draw_text

logger = logging.getLogger(__name__)


class SurveillancePipeline:
    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config_path = config_path
        self.config = load_yaml_config(config_path)
        ensure_runtime_dirs(self.config)

        self.people = self._load_people()
        self.detector = build_person_detector(self.config)
        tracker_config = self.config.get("tracker", {})
        self.tracker = CentroidTracker(
            max_distance=int(tracker_config.get("max_distance", 90)),
            max_missed=int(tracker_config.get("max_missed", 20)),
        )
        face_config = self.config.get("face", {})
        self.face_recognizer = SimpleFaceRecognizer(
            self.people,
            match_threshold=float(face_config.get("match_threshold", 0.88)),
        )
        self.region_manager = RegionManager(self.config.get("regions", []))
        self.rule_engine = BehaviorRuleEngine(self.config, self.region_manager.by_name)
        self.db = DatabaseManager(self.config.get("storage", {}).get("db_path", "data/db/mvp_surveillance.db"))
        self.db.upsert_people(self.people)

        self.frame_index = 0
        self.track_log_interval = int(self.config.get("storage", {}).get("track_log_interval_frames", 10))

    @property
    def detector_name(self) -> str:
        return self.detector.name

    def reload_face_gallery(self) -> int:
        self.people = self._load_people()
        self.face_recognizer = SimpleFaceRecognizer(
            self.people,
            match_threshold=float(self.config.get("face", {}).get("match_threshold", 0.88)),
        )
        self.db.upsert_people(self.people)
        return len(self.face_recognizer.gallery)

    def process_frame(self, frame) -> tuple:
        timestamp = datetime.now()
        self.frame_index += 1
        annotated = frame.copy()
        self.region_manager.draw_regions(annotated)

        detections = self.detector.detect(frame)
        active_tracks, _ = self.tracker.update(detections, timestamp)

        alerts: list[AlertRecord] = []
        for track in active_tracks:
            region = self.region_manager.get_region_for_target(track.bbox, annotated.shape)
            track.last_region = track.current_region
            track.current_region = region.name if region else ""

            self._maybe_recognize_identity(frame, track, region, timestamp)
            self._draw_track(annotated, track, region.name if region else "")

            if self.frame_index % self.track_log_interval == 0:
                self.db.log_track_event(
                    frame_index=self.frame_index,
                    track_id=track.track_id,
                    person_code=track.person_code,
                    person_name=track.person_name,
                    person_type=track.person_type,
                    region_name=track.current_region,
                    bbox=track.bbox,
                    event_time=timestamp.isoformat(timespec="seconds"),
                )

            for alert in self.rule_engine.evaluate(track, timestamp):
                alert.snapshot_path = self._save_snapshot(annotated, track, alert, timestamp)
                self.db.log_alert(alert)
                alerts.append(alert)

        self.rule_engine.cleanup({track.track_id for track in active_tracks})
        status = {
            "frame_index": self.frame_index,
            "track_count": len(active_tracks),
            "detector": self.detector_name,
            "gallery_size": len(self.face_recognizer.gallery),
        }
        return annotated, active_tracks, alerts, status

    def close(self) -> None:
        self.db.close()

    def reload_region_config(self) -> int:
        self.config = load_yaml_config(self.config_path)
        self.region_manager = RegionManager(self.config.get("regions", []))
        self.rule_engine = BehaviorRuleEngine(self.config, self.region_manager.by_name)
        return len(self.region_manager.regions)

    def _load_people(self) -> list[PersonProfile]:
        face_config = self.config.get("face", {})
        people_config_path = face_config.get("people_config", "config/people.yaml")
        items = load_people_config(people_config_path)
        return [
            PersonProfile(
                person_code=item["person_code"],
                name=item.get("name", item["person_code"]),
                person_type=item.get("person_type", "employee"),
                department=item.get("department", ""),
                position=item.get("position", ""),
                remark=item.get("remark", ""),
                face_images=item.get("face_images", []),
            )
            for item in items
        ]

    def _maybe_recognize_identity(self, frame, track: TrackState, region, timestamp: datetime) -> None:
        if track.person_type != "unknown":
            return
        if track.last_recognition_at is not None and (timestamp - track.last_recognition_at).total_seconds() < 1.0:
            return
        if region is not None and region.region_type not in {"entry", "office", "restricted"}:
            return

        result = self.face_recognizer.recognize(frame, track.bbox)
        track.last_recognition_at = timestamp
        if not result.matched or result.person is None:
            return

        track.person_code = result.person.person_code
        track.person_name = result.person.name
        track.person_type = result.person.person_type

    def _draw_track(self, frame, track: TrackState, region_name: str) -> None:
        x1, y1, x2, y2 = track.bbox
        color = (0, 220, 0) if track.person_type == "employee" else (0, 180, 255)
        if track.person_type == "unknown":
            color = (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"T{track.track_id} {track.person_name}"
        if region_name:
            label += f" | {region_name}"
        draw_text(
            frame,
            label,
            (x1 + 2, max(4, y1 - 34)),
            color=color,
            font_size=24,
            background_color=(255, 255, 255),
        )
        for start, end in zip(track.trail[:-1], track.trail[1:]):
            cv2.line(frame, start, end, color, 2)

    def _save_snapshot(
        self,
        frame,
        track: TrackState,
        alert: AlertRecord,
        timestamp: datetime,
    ) -> str:
        snapshot_dir = Path(self.config.get("storage", {}).get("snapshot_dir", "data/snapshots"))
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        file_name = (
            f"{timestamp.strftime('%Y%m%d_%H%M%S')}_track{track.track_id}_{alert.alert_code.lower()}.jpg"
        )
        output_path = snapshot_dir / file_name
        cv2.imwrite(str(output_path), frame)
        return str(output_path)
