from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import combinations

from app.entities import InteractionEventRecord


@dataclass
class InteractionPairContext:
    region_name: str = ""
    same_region_started_at: datetime | None = None
    close_started_at: datetime | None = None
    co_presence_emitted: bool = False
    close_contact_emitted: bool = False


class InteractionEventEngine:
    def __init__(self, config: dict, regions_by_name: dict) -> None:
        interaction_config = config.get("interaction", {})
        self.regions_by_name = regions_by_name
        self.enabled_region_types = set(
            interaction_config.get("enabled_region_types", ["office", "restricted", "custom"])
        )
        self.co_presence_threshold_seconds = int(
            interaction_config.get("co_presence_threshold_seconds", 3)
        )
        self.close_contact_threshold_seconds = int(
            interaction_config.get("close_contact_threshold_seconds", 2)
        )
        self.close_distance_px = int(interaction_config.get("close_distance_px", 160))
        self.pair_contexts: dict[tuple[int, int], InteractionPairContext] = {}

    def evaluate_tracks(self, tracks: list, timestamp: datetime) -> list[InteractionEventRecord]:
        events: list[InteractionEventRecord] = []
        active_pair_keys: set[tuple[int, int]] = set()

        valid_tracks = [track for track in tracks if track.face_bbox is not None and track.current_region]
        for track_a, track_b in combinations(valid_tracks, 2):
            if track_a.current_region != track_b.current_region:
                continue

            region_type = self._get_region_type(track_a.current_region)
            if region_type not in self.enabled_region_types:
                continue

            pair_key = self._build_pair_key(track_a.track_id, track_b.track_id)
            active_pair_keys.add(pair_key)
            context = self.pair_contexts.setdefault(pair_key, InteractionPairContext())

            if context.region_name != track_a.current_region:
                context.region_name = track_a.current_region
                context.same_region_started_at = timestamp
                context.close_started_at = None
                context.co_presence_emitted = False
                context.close_contact_emitted = False

            if context.same_region_started_at is None:
                context.same_region_started_at = timestamp

            distance_px = int(round(self._face_center_distance(track_a.face_bbox, track_b.face_bbox)))
            same_region_duration = int((timestamp - context.same_region_started_at).total_seconds())

            if (
                same_region_duration >= self.co_presence_threshold_seconds
                and not context.co_presence_emitted
            ):
                events.append(
                    self._build_event(
                        event_type="co_presence",
                        track_a=track_a,
                        track_b=track_b,
                        region_name=track_a.current_region,
                        duration_seconds=same_region_duration,
                        distance_px=distance_px,
                        timestamp=timestamp,
                    )
                )
                context.co_presence_emitted = True

            if distance_px <= self.close_distance_px:
                if context.close_started_at is None:
                    context.close_started_at = timestamp
                close_duration = int((timestamp - context.close_started_at).total_seconds())
                if (
                    close_duration >= self.close_contact_threshold_seconds
                    and not context.close_contact_emitted
                ):
                    events.append(
                        self._build_event(
                            event_type="close_contact",
                            track_a=track_a,
                            track_b=track_b,
                            region_name=track_a.current_region,
                            duration_seconds=close_duration,
                            distance_px=distance_px,
                            timestamp=timestamp,
                        )
                    )
                    context.close_contact_emitted = True
            else:
                context.close_started_at = None

        self.cleanup_active_pairs(active_pair_keys)
        return events

    def cleanup(self, active_track_ids: set[int]) -> None:
        for pair_key in list(self.pair_contexts.keys()):
            if pair_key[0] not in active_track_ids or pair_key[1] not in active_track_ids:
                self.pair_contexts.pop(pair_key, None)

    def cleanup_active_pairs(self, active_pair_keys: set[tuple[int, int]]) -> None:
        for pair_key in list(self.pair_contexts.keys()):
            if pair_key not in active_pair_keys:
                self.pair_contexts.pop(pair_key, None)

    def _build_event(
        self,
        event_type: str,
        track_a,
        track_b,
        region_name: str,
        duration_seconds: int,
        distance_px: int,
        timestamp: datetime,
    ) -> InteractionEventRecord:
        return InteractionEventRecord(
            event_type=event_type,
            region_name=region_name,
            track_id_a=track_a.track_id,
            track_id_b=track_b.track_id,
            person_code_a=track_a.person_code,
            person_name_a=track_a.person_name,
            person_type_a=track_a.person_type,
            person_code_b=track_b.person_code,
            person_name_b=track_b.person_name,
            person_type_b=track_b.person_type,
            duration_seconds=duration_seconds,
            distance_px=distance_px,
            created_at=timestamp,
        )

    def _get_region_type(self, region_name: str) -> str:
        region = self.regions_by_name.get(region_name)
        if region is None:
            return ""
        return region.region_type

    def _face_center_distance(self, bbox_a, bbox_b) -> float:
        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b
        center_a = ((ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0)
        center_b = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)
        dx = center_a[0] - center_b[0]
        dy = center_a[1] - center_b[1]
        return (dx * dx + dy * dy) ** 0.5

    def _build_pair_key(self, track_id_a: int, track_id_b: int) -> tuple[int, int]:
        if track_id_a < track_id_b:
            return track_id_a, track_id_b
        return track_id_b, track_id_a
