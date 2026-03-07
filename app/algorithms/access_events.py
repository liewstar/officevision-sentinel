from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.entities import AccessEventRecord


@dataclass
class AccessTrackContext:
    inside_office: bool = False


class AccessEventEngine:
    def __init__(self, config: dict, regions_by_name: dict) -> None:
        access_config = config.get("access", {})
        self.regions_by_name = regions_by_name
        self.entry_region_types = set(access_config.get("entry_region_types", ["entry"]))
        self.inside_region_types = set(access_config.get("inside_region_types", ["office", "restricted"]))
        self.cooldown_seconds = int(access_config.get("event_cooldown_seconds", 8))
        self.track_contexts: dict[int, AccessTrackContext] = {}
        self.last_event_time: dict[tuple[int, str], datetime] = {}

    def evaluate_track(self, track, timestamp: datetime) -> list[AccessEventRecord]:
        context = self.track_contexts.setdefault(track.track_id, AccessTrackContext())

        current_region_type = self._get_region_type(track.current_region)
        last_region_type = self._get_region_type(track.last_region)
        events: list[AccessEventRecord] = []

        if not context.inside_office and current_region_type in self.inside_region_types:
            event = self._build_event(
                event_type="enter",
                track=track,
                region_name=track.current_region,
                from_region=track.last_region,
                to_region=track.current_region,
                timestamp=timestamp,
            )
            if event is not None:
                events.append(event)
            context.inside_office = True
            return events

        if context.inside_office and last_region_type in self.inside_region_types and current_region_type in self.entry_region_types:
            event = self._build_event(
                event_type="exit",
                track=track,
                region_name=track.last_region or track.current_region,
                from_region=track.last_region,
                to_region=track.current_region,
                timestamp=timestamp,
            )
            if event is not None:
                events.append(event)
            context.inside_office = False
            return events

        if current_region_type in self.inside_region_types:
            context.inside_office = True
        elif current_region_type in self.entry_region_types and last_region_type not in self.inside_region_types:
            context.inside_office = False

        return events

    def cleanup(self, active_track_ids: set[int]) -> None:
        for track_id in list(self.track_contexts.keys()):
            if track_id not in active_track_ids:
                self.track_contexts.pop(track_id, None)
        for key, event_time in list(self.last_event_time.items()):
            track_id, _ = key
            if track_id not in active_track_ids and (datetime.now() - event_time).total_seconds() > self.cooldown_seconds:
                self.last_event_time.pop(key, None)

    def _build_event(
        self,
        event_type: str,
        track,
        region_name: str,
        from_region: str,
        to_region: str,
        timestamp: datetime,
    ) -> AccessEventRecord | None:
        key = (track.track_id, event_type)
        last_time = self.last_event_time.get(key)
        if last_time is not None and (timestamp - last_time).total_seconds() < self.cooldown_seconds:
            return None
        self.last_event_time[key] = timestamp
        return AccessEventRecord(
            event_type=event_type,
            track_id=track.track_id,
            region_name=region_name,
            from_region=from_region,
            to_region=to_region,
            person_code=track.person_code,
            person_name=track.person_name,
            person_type=track.person_type,
            created_at=timestamp,
        )

    def _get_region_type(self, region_name: str) -> str:
        if not region_name:
            return ""
        region = self.regions_by_name.get(region_name)
        if region is None:
            return ""
        return region.region_type
