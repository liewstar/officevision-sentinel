from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2

from app.algorithms.detector import build_person_detector
from app.algorithms.access_events import AccessEventEngine
from app.algorithms.face_recognition import build_face_recognizer
from app.algorithms.interaction_events import InteractionEventEngine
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
        self.face_recognizer = build_face_recognizer(self.config, self.people)
        self.region_manager = RegionManager(self.config.get("regions", []))
        self.access_event_engine = AccessEventEngine(self.config, self.region_manager.by_name)
        self.interaction_event_engine = InteractionEventEngine(self.config, self.region_manager.by_name)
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
        self.face_recognizer = build_face_recognizer(self.config, self.people)
        self.db.upsert_people(self.people)
        return len(self.face_recognizer.gallery)

    def process_frame(self, frame) -> tuple:
        timestamp = datetime.now()
        self.frame_index += 1
        annotated = frame.copy()
        self.region_manager.draw_regions(annotated)

        detections = self.detector.detect(frame)
        active_tracks, removed_tracks = self.tracker.update(detections, timestamp)

        self._apply_face_recognition(frame, active_tracks, timestamp)

        alerts: list[AlertRecord] = []
        access_events = []
        for track in active_tracks:
            if track.face_bbox is not None:
                region = self.region_manager.get_region_for_face(track.face_bbox, annotated.shape)
                track.last_region = track.current_region
                track.current_region = region.name if region else ""
            elif track.face_misses > 3:
                track.last_region = track.current_region
                track.current_region = ""

            for access_event in self.access_event_engine.evaluate_track(track, timestamp):
                self.db.log_access_event(access_event)
                access_events.append(access_event)

        interaction_events = self.interaction_event_engine.evaluate_tracks(active_tracks, timestamp)
        for interaction_event in interaction_events:
            self.db.log_interaction_event(interaction_event)

        for track in active_tracks:
            self._draw_track(annotated, track, track.current_region)

            if self.frame_index % self.track_log_interval == 0:
                self.db.log_track_event(
                    frame_index=self.frame_index,
                    track_id=track.track_id,
                    person_code=track.person_code,
                    person_name=track.person_name,
                    person_type=track.person_type,
                    region_name=track.current_region,
                    bbox=self._get_log_bbox(track),
                    event_time=timestamp.isoformat(timespec="seconds"),
                )

            for alert in self.rule_engine.evaluate(track, active_tracks, timestamp):
                alert.snapshot_path = self._save_snapshot(annotated, track, alert, timestamp)
                self.db.log_alert(alert)
                alerts.append(alert)

        active_track_ids = {track.track_id for track in active_tracks}
        self.rule_engine.cleanup(active_track_ids)
        self.access_event_engine.cleanup(active_track_ids)
        self.interaction_event_engine.cleanup(active_track_ids)
        status = {
            "frame_index": self.frame_index,
            "track_count": len(active_tracks),
            "detector": self.detector_name,
            "gallery_size": len(self.face_recognizer.gallery),
            "access_event_count": len(access_events),
            "interaction_event_count": len(interaction_events),
        }
        return annotated, active_tracks, alerts, status

    def close(self) -> None:
        self.db.close()

    def reload_region_config(self) -> int:
        self.config = load_yaml_config(self.config_path)
        self.region_manager = RegionManager(self.config.get("regions", []))
        self.access_event_engine = AccessEventEngine(self.config, self.region_manager.by_name)
        self.interaction_event_engine = InteractionEventEngine(self.config, self.region_manager.by_name)
        self.rule_engine = BehaviorRuleEngine(self.config, self.region_manager.by_name)
        return len(self.region_manager.regions)

    def list_recent_access_events(self, limit: int = 100) -> list[dict]:
        return self.db.list_recent_access_events(limit=limit)

    def list_recent_interaction_events(self, limit: int = 100) -> list[dict]:
        return self.db.list_recent_interaction_events(limit=limit)

    def list_person_archives(self, limit: int = 200) -> list[dict]:
        return self.db.list_person_archives(limit=limit)

    def list_daily_access_summary(self, limit: int = 200) -> list[dict]:
        return self.db.list_daily_access_summary(limit=limit)

    def list_recent_alert_records(self, limit: int = 200) -> list[dict]:
        return self.db.list_recent_alert_records(limit=limit)

    def list_region_dwell_summary(self, limit: int = 200) -> list[dict]:
        return self.db.list_region_dwell_summary(limit=limit)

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

    def _apply_face_recognition(self, frame, active_tracks: list[TrackState], timestamp: datetime) -> None:
        candidate_results: list[tuple[float, float, TrackState, object]] = []
        for track in active_tracks:
            track.face_bbox = None
            track.face_score = 0.0

            result = self.face_recognizer.recognize(frame, track.bbox)
            track.last_recognition_at = timestamp
            if result.face_bbox is None:
                track.face_misses += 1
                continue

            association_score = self._score_face_track_association(track.bbox, result.face_bbox)
            if association_score is None:
                track.face_misses += 1
                continue

            candidate_results.append((association_score, result.score, track, result))

        if not candidate_results:
            return

        used_tracks: set[int] = set()
        used_faces: list[tuple[int, int, int, int]] = []
        candidate_results.sort(key=lambda item: (item[0], item[1]), reverse=True)

        for association_score, match_score, track, result in candidate_results:
            if track.track_id in used_tracks:
                continue
            if any(self._bbox_iou(result.face_bbox, used_face) > 0.45 for used_face in used_faces):
                continue

            track.face_bbox = result.face_bbox
            track.face_misses = 0
            self._append_face_trail(track, result.face_bbox)

            if track.person_type == "unknown":
                if result.matched and result.person is not None:
                    track.person_code = result.person.person_code
                    track.person_name = result.person.name
                    track.person_type = result.person.person_type
                    track.face_score = match_score
            elif result.matched and result.person is not None and result.person.person_code == track.person_code:
                track.face_score = match_score

            used_tracks.add(track.track_id)
            used_faces.append(result.face_bbox)

    def _score_face_track_association(
        self,
        track_bbox: tuple[int, int, int, int],
        face_bbox: tuple[int, int, int, int],
    ) -> float | None:
        tx1, ty1, tx2, ty2 = track_bbox
        fx1, fy1, fx2, fy2 = face_bbox
        track_width = max(1, tx2 - tx1)
        track_height = max(1, ty2 - ty1)
        face_width = max(1, fx2 - fx1)
        face_height = max(1, fy2 - fy1)
        face_area = face_width * face_height

        face_center_x = (fx1 + fx2) / 2
        face_center_y = (fy1 + fy2) / 2
        track_center_x = (tx1 + tx2) / 2
        expected_face_y = ty1 + track_height * 0.36

        if not (tx1 - track_width * 0.05 <= face_center_x <= tx2 + track_width * 0.05):
            return None
        if not (ty1 <= face_center_y <= ty1 + track_height * 0.68):
            return None

        contain_ratio = self._intersection_area(track_bbox, face_bbox) / max(1, face_area)
        if contain_ratio < 0.88:
            return None

        face_height_ratio = face_height / track_height
        face_width_ratio = face_width / track_width
        if not (0.08 <= face_height_ratio <= 0.82):
            return None
        if not (0.06 <= face_width_ratio <= 0.78):
            return None

        dx = abs(face_center_x - track_center_x) / max(1.0, track_width * 0.6)
        dy = abs(face_center_y - expected_face_y) / max(1.0, track_height * 0.45)
        spatial_score = max(0.0, 1.0 - (dx * 0.55 + dy * 0.45))
        return spatial_score + contain_ratio * 0.25

    def _intersection_area(
        self,
        bbox_a: tuple[int, int, int, int],
        bbox_b: tuple[int, int, int, int],
    ) -> int:
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0
        return (inter_x2 - inter_x1) * (inter_y2 - inter_y1)

    def _bbox_iou(
        self,
        bbox_a: tuple[int, int, int, int],
        bbox_b: tuple[int, int, int, int],
    ) -> float:
        intersection = self._intersection_area(bbox_a, bbox_b)
        if intersection <= 0:
            return 0.0
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return intersection / max(1.0, area_a + area_b - intersection)

    def _draw_track(self, frame, track: TrackState, region_name: str) -> None:
        color = (0, 220, 0) if track.person_type == "employee" else (0, 180, 255)
        if track.person_type == "unknown":
            color = (0, 0, 255)

        if track.face_bbox is not None:
            fx1, fy1, fx2, fy2 = track.face_bbox
            cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), color, 2)

            face_label = f"T{track.track_id} {track.person_name}"
            if region_name:
                face_label += f" | {region_name}"
            if track.face_score > 0:
                similarity_percent = max(0, min(100, int(round(track.face_score * 100))))
                face_label += f" | 相似度{similarity_percent}%"

            draw_text(
                frame,
                face_label,
                (fx1 + 2, max(4, fy1 - 34)),
                color=color,
                font_size=22,
                background_color=(255, 255, 255),
            )

        for start, end in zip(track.face_trail[:-1], track.face_trail[1:]):
            cv2.line(frame, start, end, color, 2)

    def _append_face_trail(self, track: TrackState, face_bbox: tuple[int, int, int, int]) -> None:
        fx1, fy1, fx2, fy2 = face_bbox
        face_center = ((fx1 + fx2) // 2, (fy1 + fy2) // 2)
        track.face_trail.append(face_center)
        if len(track.face_trail) > 40:
            track.face_trail.pop(0)

    def _get_log_bbox(self, track: TrackState) -> tuple[int, int, int, int]:
        if track.face_bbox is not None:
            return track.face_bbox
        return track.bbox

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
