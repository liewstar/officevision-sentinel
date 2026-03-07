from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from app.entities import Detection


@dataclass
class TrackState:
    track_id: int
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    first_seen: datetime
    last_seen: datetime
    misses: int = 0
    trail: list[tuple[int, int]] = field(default_factory=list)
    person_code: str = ""
    person_name: str = "未知人员"
    person_type: str = "unknown"
    current_region: str = ""
    last_region: str = ""
    last_recognition_at: datetime | None = None
    face_bbox: tuple[int, int, int, int] | None = None
    face_score: float = 0.0
    face_misses: int = 0
    face_trail: list[tuple[int, int]] = field(default_factory=list)
    identity_history: list[tuple[str, float]] = field(default_factory=list)
    recent_candidate_code: str = ""
    recent_candidate_score: float = 0.0
    recent_candidate_margin: float = 0.0
    face_quality: float = 0.0
    unknown_streak: int = 0


class CentroidTracker:
    def __init__(self, max_distance: int = 90, max_missed: int = 20) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self._tracks: dict[int, TrackState] = {}
        self._next_track_id = 1

    @property
    def tracks(self) -> dict[int, TrackState]:
        return self._tracks

    def update(
        self,
        detections: list[Detection],
        timestamp: datetime,
    ) -> tuple[list[TrackState], list[TrackState]]:
        removed: list[TrackState] = []
        if not detections:
            for track_id in list(self._tracks.keys()):
                self._tracks[track_id].misses += 1
                if self._tracks[track_id].misses > self.max_missed:
                    removed.append(self._tracks.pop(track_id))
            return list(self._tracks.values()), removed

        if not self._tracks:
            for detection in detections:
                self._create_track(detection, timestamp)
            return list(self._tracks.values()), removed

        track_ids = list(self._tracks.keys())
        track_centers = np.array([self._tracks[track_id].center for track_id in track_ids], dtype=np.float32)
        detection_centers = np.array([detection.center for detection in detections], dtype=np.float32)
        distances = np.linalg.norm(track_centers[:, None, :] - detection_centers[None, :, :], axis=2)

        assigned_tracks: set[int] = set()
        assigned_detections: set[int] = set()

        while distances.size:
            track_idx, detection_idx = np.unravel_index(np.argmin(distances), distances.shape)
            distance = distances[track_idx, detection_idx]
            if distance > self.max_distance:
                break
            track_id = track_ids[track_idx]
            if track_id in assigned_tracks or detection_idx in assigned_detections:
                distances[track_idx, detection_idx] = np.inf
                continue
            self._update_track(self._tracks[track_id], detections[detection_idx], timestamp)
            assigned_tracks.add(track_id)
            assigned_detections.add(detection_idx)
            distances[track_idx, :] = np.inf
            distances[:, detection_idx] = np.inf
            if not np.isfinite(distances).any():
                break

        for track_id in track_ids:
            if track_id in assigned_tracks:
                continue
            track = self._tracks[track_id]
            track.misses += 1
            if track.misses > self.max_missed:
                removed.append(self._tracks.pop(track_id))

        for detection_idx, detection in enumerate(detections):
            if detection_idx not in assigned_detections:
                self._create_track(detection, timestamp)

        return list(self._tracks.values()), removed

    def _create_track(self, detection: Detection, timestamp: datetime) -> None:
        track = TrackState(
            track_id=self._next_track_id,
            bbox=detection.bbox,
            center=detection.center,
            first_seen=timestamp,
            last_seen=timestamp,
            trail=[detection.center],
        )
        self._tracks[self._next_track_id] = track
        self._next_track_id += 1

    def _update_track(self, track: TrackState, detection: Detection, timestamp: datetime) -> None:
        track.bbox = detection.bbox
        track.center = detection.center
        track.last_seen = timestamp
        track.misses = 0
        track.trail.append(detection.center)
        if len(track.trail) > 40:
            track.trail.pop(0)
