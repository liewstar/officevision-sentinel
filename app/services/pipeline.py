from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2

from app.algorithms.access_events import AccessEventEngine
from app.algorithms.detector import build_person_detector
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
        self.people_by_code = {person.person_code: person for person in self.people}
        self.detector = build_person_detector(self.config)

        tracker_config = self.config.get("tracker", {})
        self.tracker = CentroidTracker(
            max_distance=int(tracker_config.get("max_distance", 90)),
            max_missed=int(tracker_config.get("max_missed", 20)),
        )

        self.face_recognizer = build_face_recognizer(self.config, self.people)
        self._load_face_runtime_config()

        self.region_manager = RegionManager(self.config.get("regions", []))
        self.access_event_engine = AccessEventEngine(self.config, self.region_manager.by_name)
        self.interaction_event_engine = InteractionEventEngine(self.config, self.region_manager.by_name)
        self.rule_engine = BehaviorRuleEngine(self.config, self.region_manager.by_name)

        self.db = DatabaseManager(self.config.get("storage", {}).get("db_path", "data/db/officevision_sentinel.db"))
        self.db.upsert_people(self.people)

        self.frame_index = 0
        self.track_log_interval = int(self.config.get("storage", {}).get("track_log_interval_frames", 10))

    @property
    def detector_name(self) -> str:
        return self.detector.name

    def reload_face_gallery(self) -> int:
        self.people = self._load_people()
        self.people_by_code = {person.person_code: person for person in self.people}
        self.face_recognizer = build_face_recognizer(self.config, self.people)
        self._load_face_runtime_config()
        self.db.upsert_people(self.people)
        return len(self.face_recognizer.gallery)

    def process_frame(self, frame) -> tuple:
        timestamp = datetime.now()
        self.frame_index += 1
        annotated = frame.copy()
        self.region_manager.draw_regions(annotated)

        detections = self.detector.detect(frame)
        active_tracks, _ = self.tracker.update(detections, timestamp)
        recognition_tracks: list[TrackState] = []
        for track in active_tracks:
            if track.face_bbox is None:
                recognition_tracks.append(track)
                continue

            interval = (
                self.face_recognition_interval_frames
                if track.person_type == "unknown"
                else self.face_recognition_known_interval_frames
            )
            if interval <= 1 or self.frame_index % interval == 0:
                recognition_tracks.append(track)
        if recognition_tracks:
            self._apply_face_recognition(frame, recognition_tracks, timestamp)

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
            "face_backend": self.face_recognizer.name,
            "gallery_size": len(self.face_recognizer.gallery),
            "access_event_count": len(access_events),
            "interaction_event_count": len(interaction_events),
            "recognized_track_count": sum(1 for track in active_tracks if track.person_type != "unknown"),
        }
        return annotated, active_tracks, alerts, status

    def close(self) -> None:
        self.db.close()

    def reload_region_config(self) -> int:
        self.config = load_yaml_config(self.config_path)
        self._load_face_runtime_config()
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

    def _load_face_runtime_config(self) -> None:
        face_config = self.config.get("face", {})
        self.face_vote_window = int(face_config.get("vote_window", 6))
        self.face_vote_min_count = int(face_config.get("vote_min_count", 3))
        self.face_switch_min_count = int(face_config.get("switch_min_count", 4))
        self.face_vote_min_score = float(face_config.get("vote_min_score", 0.34))
        self.face_vote_candidate_threshold = float(face_config.get("vote_candidate_threshold", 0.28))
        self.face_strong_match_threshold = float(face_config.get("strong_match_threshold", 0.38))
        self.face_margin_threshold = float(face_config.get("margin_threshold", 0.08))
        self.face_quality_threshold = float(face_config.get("quality_threshold", 0.20))
        self.face_detector_accept_threshold = float(face_config.get("detector_accept_threshold", 0.80))
        self.face_release_unknown_frames = int(face_config.get("release_unknown_frames", 6))
        self.face_support_ratio = float(face_config.get("support_ratio", 0.50))
        self.face_switch_support_ratio = float(face_config.get("switch_support_ratio", 0.65))
        self.face_recognition_interval_frames = max(1, int(face_config.get("recognition_interval_frames", 2)))
        self.face_recognition_known_interval_frames = max(
            1,
            int(face_config.get("recognition_known_interval_frames", 10)),
        )

    def _apply_face_recognition(self, frame, active_tracks: list[TrackState], timestamp: datetime) -> None:
        candidate_results: list[tuple[float, float, TrackState, object]] = []
        track_results: dict[int, object] = {}

        for track in active_tracks:
            track.face_bbox = None
            track.recent_candidate_code = ""
            track.recent_candidate_score = 0.0
            track.recent_candidate_margin = 0.0
            track.face_quality = 0.0

            result = self.face_recognizer.recognize(frame, track.bbox)
            track_results[track.track_id] = result
            track.last_recognition_at = timestamp

            if result.face_bbox is None:
                track.face_misses += 1
                continue

            track.face_quality = result.quality_score
            if result.candidate_person is not None:
                track.recent_candidate_code = result.candidate_person.person_code
                track.recent_candidate_score = result.score
                track.recent_candidate_margin = result.score - result.second_best_score

            association_score = self._score_face_track_association(track.bbox, result.face_bbox)
            if association_score is None:
                track.face_misses += 1
                continue

            candidate_results.append((association_score, result.score, track, result))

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

            used_tracks.add(track.track_id)
            used_faces.append(result.face_bbox)

        for track in active_tracks:
            result = track_results.get(track.track_id)
            if result is None:
                self._append_identity_observation(track, "", 0.0)
                self._stabilize_identity(track)
                continue

            if track.track_id in used_tracks and track.face_bbox is not None:
                candidate_code, candidate_score = self._extract_identity_observation(track, result)
                self._append_identity_observation(track, candidate_code, candidate_score)
            else:
                self._append_identity_observation(track, "", 0.0)

            self._stabilize_identity(track)

    def _extract_identity_observation(self, track: TrackState, result) -> tuple[str, float]:
        if result.face_bbox is None or result.candidate_person is None:
            return "", 0.0

        if result.quality_score < self.face_quality_threshold:
            return "", 0.0
        if result.detector_score < self.face_detector_accept_threshold:
            return "", 0.0

        margin = result.score - result.second_best_score
        candidate_code = result.candidate_person.person_code

        if (
            track.person_code
            and candidate_code == track.person_code
            and result.score >= max(0.0, self.face_vote_candidate_threshold - 0.03)
            and margin >= self.face_margin_threshold * 0.35
        ):
            return candidate_code, result.score

        if result.score >= self.face_strong_match_threshold and margin >= self.face_margin_threshold * 0.5:
            return candidate_code, result.score

        if result.score >= self.face_vote_candidate_threshold and margin >= self.face_margin_threshold:
            return candidate_code, result.score

        return "", 0.0

    def _append_identity_observation(self, track: TrackState, candidate_code: str, candidate_score: float) -> None:
        track.identity_history.append((candidate_code, candidate_score))
        if len(track.identity_history) > self.face_vote_window:
            track.identity_history.pop(0)

    def _stabilize_identity(self, track: TrackState) -> None:
        history = track.identity_history[-self.face_vote_window :]
        if not history:
            return

        score_by_code: dict[str, list[float]] = {}
        for candidate_code, candidate_score in history:
            if not candidate_code:
                continue
            score_by_code.setdefault(candidate_code, []).append(candidate_score)

        if not score_by_code:
            track.unknown_streak += 1
            if track.unknown_streak >= self.face_release_unknown_frames:
                self._clear_track_identity(track)
            return

        best_code = max(
            score_by_code,
            key=lambda code: (
                len(score_by_code[code]),
                sum(score_by_code[code]) / max(1, len(score_by_code[code])),
                max(score_by_code[code]),
            ),
        )
        best_scores = score_by_code[best_code]
        best_count = len(best_scores)
        avg_score = sum(best_scores) / max(1, best_count)
        support_ratio = best_count / max(1, len(history))

        if track.person_code:
            if best_code == track.person_code:
                track.face_score = avg_score
                track.unknown_streak = 0
                return

            if (
                best_count >= self.face_switch_min_count
                and avg_score >= self.face_vote_min_score
                and support_ratio >= self.face_switch_support_ratio
            ):
                self._apply_track_identity(track, best_code, avg_score)
                return
            return

        if (
            best_count >= self.face_vote_min_count
            and avg_score >= self.face_vote_min_score
            and support_ratio >= self.face_support_ratio
        ):
            self._apply_track_identity(track, best_code, avg_score)
            return

        track.unknown_streak += 1

    def _apply_track_identity(self, track: TrackState, person_code: str, score: float) -> None:
        person = self.people_by_code.get(person_code)
        if person is None:
            return
        track.person_code = person.person_code
        track.person_name = person.name
        track.person_type = person.person_type
        track.face_score = score
        track.unknown_streak = 0

    def _clear_track_identity(self, track: TrackState) -> None:
        track.person_code = ""
        track.person_name = "未知人员"
        track.person_type = "unknown"
        track.face_score = 0.0
        track.unknown_streak = 0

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
        file_name = f"{timestamp.strftime('%Y%m%d_%H%M%S')}_track{track.track_id}_{alert.alert_code.lower()}.jpg"
        output_path = snapshot_dir / file_name
        cv2.imwrite(str(output_path), frame)
        return str(output_path)
