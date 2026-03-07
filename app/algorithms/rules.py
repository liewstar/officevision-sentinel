from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

from app.entities import AlertRecord


@dataclass
class TrackRuleContext:
    current_region: str = ""
    region_entered_at: datetime | None = None


class BehaviorRuleEngine:
    def __init__(self, config: dict, regions_by_name: dict) -> None:
        rules = config.get("rules", {})
        self.regions_by_name = regions_by_name
        self.cooldown_seconds = int(rules.get("alert_cooldown_seconds", 10))
        self.work_hours = self._parse_work_hours(rules.get("work_hours", ["08:00", "20:00"]))
        self.visitor_grace_seconds = int(rules.get("visitor_grace_seconds", 8))
        self.track_contexts: dict[int, TrackRuleContext] = {}
        self.last_alert_time: dict[tuple[int, str, str], datetime] = {}

    def evaluate(self, track, active_tracks: list, timestamp: datetime) -> list[AlertRecord]:
        context = self.track_contexts.setdefault(track.track_id, TrackRuleContext())
        if track.current_region != context.current_region:
            context.current_region = track.current_region
            context.region_entered_at = timestamp if track.current_region else None

        alerts: list[AlertRecord] = []
        if not track.current_region:
            return alerts

        region = self.regions_by_name.get(track.current_region)
        if region is None:
            return alerts

        dwell_seconds = 0
        if context.region_entered_at is not None:
            dwell_seconds = int((timestamp - context.region_entered_at).total_seconds())

        if region.max_dwell_seconds > 0 and dwell_seconds > region.max_dwell_seconds:
            alert = self._build_alert(
                code="DWELL_TIMEOUT",
                level=region.alert_level,
                description=f"目标在区域 {region.name} 停留超过 {region.max_dwell_seconds} 秒",
                track=track,
                region_name=region.name,
                timestamp=timestamp,
            )
            if alert:
                alerts.append(alert)

        if region.region_type == "restricted" and track.person_type != "employee":
            alert = self._build_alert(
                code="RESTRICTED_ACCESS",
                level="high",
                description=f"{track.person_name} 进入受限区域 {region.name}",
                track=track,
                region_name=region.name,
                timestamp=timestamp,
            )
            if alert:
                alerts.append(alert)

        if region.region_type == "office" and track.person_type == "unknown":
            alert = self._build_alert(
                code="UNKNOWN_IN_OFFICE",
                level="medium",
                description=f"未知人员进入办公区域 {region.name}",
                track=track,
                region_name=region.name,
                timestamp=timestamp,
            )
            if alert:
                alerts.append(alert)

        if region.allowed_roles and track.person_type not in set(region.allowed_roles):
            alert = self._build_alert(
                code="ROLE_NOT_ALLOWED",
                level=region.alert_level,
                description=f"{track.person_name} 的人员类型 {track.person_type} 不允许进入区域 {region.name}",
                track=track,
                region_name=region.name,
                timestamp=timestamp,
            )
            if alert:
                alerts.append(alert)

        if (
            region.require_employee_companion
            and track.person_type == "visitor"
            and dwell_seconds >= self.visitor_grace_seconds
            and not self._has_employee_companion(track, active_tracks)
        ):
            alert = self._build_alert(
                code="VISITOR_UNESCORTED",
                level="medium",
                description=f"访客 {track.person_name} 在区域 {region.name} 内未检测到员工陪同",
                track=track,
                region_name=region.name,
                timestamp=timestamp,
            )
            if alert:
                alerts.append(alert)

        if region.region_type in {"office", "restricted"} and not self._within_work_hours(timestamp.time()):
            alert = self._build_alert(
                code="AFTER_HOURS_ACTIVITY",
                level="medium",
                description=f"非工作时间在区域 {region.name} 检测到活动",
                track=track,
                region_name=region.name,
                timestamp=timestamp,
            )
            if alert:
                alerts.append(alert)

        return alerts

    def cleanup(self, active_track_ids: set[int]) -> None:
        for track_id in list(self.track_contexts.keys()):
            if track_id not in active_track_ids:
                self.track_contexts.pop(track_id, None)

    def _has_employee_companion(self, track, active_tracks: list) -> bool:
        for other_track in active_tracks:
            if other_track.track_id == track.track_id:
                continue
            if other_track.current_region != track.current_region:
                continue
            if other_track.person_type == "employee":
                return True
        return False

    def _build_alert(self, code: str, level: str, description: str, track, region_name: str, timestamp: datetime):
        key = (track.track_id, code, region_name)
        last_time = self.last_alert_time.get(key)
        if last_time is not None and (timestamp - last_time).total_seconds() < self.cooldown_seconds:
            return None
        self.last_alert_time[key] = timestamp
        return AlertRecord(
            alert_code=code,
            alert_level=level,
            description=description,
            track_id=track.track_id,
            region_name=region_name,
            person_code=track.person_code,
            person_name=track.person_name,
            person_type=track.person_type,
            created_at=timestamp,
        )

    def _parse_work_hours(self, work_hours: list[str]) -> tuple[time, time]:
        start = datetime.strptime(work_hours[0], "%H:%M").time()
        end = datetime.strptime(work_hours[1], "%H:%M").time()
        return start, end

    def _within_work_hours(self, current_time: time) -> bool:
        start, end = self.work_hours
        return start <= current_time <= end
