from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass(slots=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str = "person"

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


@dataclass(slots=True)
class PersonProfile:
    person_code: str
    name: str
    person_type: str
    department: str = ""
    position: str = ""
    remark: str = ""
    face_images: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Region:
    name: str
    region_type: str
    points: list[tuple[float, float]]
    color: tuple[int, int, int] = (0, 255, 0)
    max_dwell_seconds: int = 0
    alert_level: str = "medium"
    allowed_roles: list[str] = field(default_factory=list)
    require_employee_companion: bool = False
    priority: int = 0


@dataclass(slots=True)
class AlertRecord:
    alert_code: str
    alert_level: str
    description: str
    track_id: int
    region_name: str
    person_code: str = ""
    person_name: str = "未知人员"
    person_type: str = "unknown"
    snapshot_path: str = ""
    created_at: datetime = field(default_factory=datetime.now)


@dataclass(slots=True)
class AccessEventRecord:
    event_type: str
    track_id: int
    region_name: str
    from_region: str = ""
    to_region: str = ""
    person_code: str = ""
    person_name: str = "未知人员"
    person_type: str = "unknown"
    created_at: datetime = field(default_factory=datetime.now)


@dataclass(slots=True)
class InteractionEventRecord:
    event_type: str
    region_name: str
    track_id_a: int
    track_id_b: int
    person_code_a: str = ""
    person_name_a: str = "未知人员"
    person_type_a: str = "unknown"
    person_code_b: str = ""
    person_name_b: str = "未知人员"
    person_type_b: str = "unknown"
    duration_seconds: int = 0
    distance_px: int = 0
    created_at: datetime = field(default_factory=datetime.now)


@dataclass(slots=True)
class FaceMatchResult:
    matched: bool
    score: float = 0.0
    person: Optional[PersonProfile] = None
    face_bbox: Optional[tuple[int, int, int, int]] = None
    candidate_person: Optional[PersonProfile] = None
    second_best_score: float = 0.0
    detector_score: float = 0.0
    quality_score: float = 0.0
