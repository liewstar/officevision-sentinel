from __future__ import annotations

import cv2
import numpy as np

from app.entities import Region
from app.utils.vision_draw import draw_text


REGION_TYPE_PRIORITY = {
    "restricted": 300,
    "office": 200,
    "entry": 100,
    "custom": 50,
}


class RegionManager:
    def __init__(self, region_configs: list[dict]) -> None:
        self.regions = [self._build_region(item) for item in region_configs]
        self.by_name = {region.name: region for region in self.regions}

    def _build_region(self, config: dict) -> Region:
        color = tuple(config.get("color", [0, 255, 0]))
        points = [tuple(point) for point in config.get("points", [])]
        return Region(
            name=config["name"],
            region_type=config.get("type", "custom"),
            points=points,
            color=color,
            max_dwell_seconds=int(config.get("max_dwell_seconds", 0)),
            alert_level=config.get("alert_level", "medium"),
            allowed_roles=list(config.get("allowed_roles", [])),
            require_employee_companion=bool(config.get("require_employee_companion", False)),
            priority=int(
                config.get(
                    "priority",
                    REGION_TYPE_PRIORITY.get(config.get("type", "custom"), 50),
                )
            ),
        )

    def get_region_for_target(
        self,
        bbox: tuple[int, int, int, int],
        frame_shape: tuple[int, int, int],
    ) -> Region | None:
        x1, y1, x2, y2 = bbox
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        foot_point = ((x1 + x2) // 2, y2)
        candidates: list[tuple[int, float, Region]] = []

        for region in self.regions:
            polygon = self._to_absolute_polygon(region, frame_shape)
            center_inside = self._point_in_polygon(center, polygon)
            foot_inside = self._point_in_polygon(foot_point, polygon)
            overlap_ratio = self._bbox_overlap_ratio(bbox, polygon, frame_shape)

            if not center_inside and not foot_inside and overlap_ratio < 0.02:
                continue

            score = region.priority * 1000
            score += 200 if foot_inside else 0
            score += 100 if center_inside else 0
            score += int(overlap_ratio * 100)
            candidates.append((score, overlap_ratio, region))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    def get_region_for_face(
        self,
        face_bbox: tuple[int, int, int, int],
        frame_shape: tuple[int, int, int],
    ) -> Region | None:
        x1, y1, x2, y2 = face_bbox
        face_center = ((x1 + x2) // 2, (y1 + y2) // 2)
        chin_point = ((x1 + x2) // 2, y2)
        candidates: list[tuple[int, float, Region]] = []

        for region in self.regions:
            polygon = self._to_absolute_polygon(region, frame_shape)
            center_inside = self._point_in_polygon(face_center, polygon)
            chin_inside = self._point_in_polygon(chin_point, polygon)
            overlap_ratio = self._bbox_overlap_ratio(face_bbox, polygon, frame_shape)

            if not center_inside and not chin_inside and overlap_ratio < 0.01:
                continue

            score = region.priority * 1000
            score += 220 if center_inside else 0
            score += 120 if chin_inside else 0
            score += int(overlap_ratio * 100)
            candidates.append((score, overlap_ratio, region))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    def draw_regions(self, frame) -> None:
        for region in self.regions:
            polygon = self._to_absolute_polygon(region, frame.shape)
            if len(polygon) < 3:
                continue
            pts = np.array(polygon, dtype=np.int32)
            cv2.polylines(frame, [pts], True, region.color, 2)
            x, y = polygon[0]
            draw_text(
                frame,
                region.name,
                (x + 6, max(4, y - 28)),
                color=region.color,
                font_size=24,
                background_color=(255, 255, 255),
            )

    def _to_absolute_polygon(self, region: Region, frame_shape: tuple[int, int, int]) -> list[tuple[int, int]]:
        height, width = frame_shape[:2]
        return [(int(px * width), int(py * height)) for px, py in region.points]

    def _bbox_overlap_ratio(
        self,
        bbox: tuple[int, int, int, int],
        polygon: list[tuple[int, int]],
        frame_shape: tuple[int, int, int],
    ) -> float:
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(frame_shape[1] - 1, x1))
        y1 = max(0, min(frame_shape[0] - 1, y1))
        x2 = max(0, min(frame_shape[1] - 1, x2))
        y2 = max(0, min(frame_shape[0] - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return 0.0

        region_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        bbox_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        cv2.fillPoly(region_mask, [np.array(polygon, dtype=np.int32)], 255)
        cv2.rectangle(bbox_mask, (x1, y1), (x2, y2), 255, thickness=-1)
        overlap = cv2.bitwise_and(region_mask, bbox_mask)
        overlap_area = cv2.countNonZero(overlap)
        bbox_area = max(1, (x2 - x1) * (y2 - y1))
        return overlap_area / bbox_area

    def _point_in_polygon(self, point: tuple[int, int], polygon: list[tuple[int, int]]) -> bool:
        x, y = point
        inside = False
        point_count = len(polygon)
        for index in range(point_count):
            x1, y1 = polygon[index]
            x2, y2 = polygon[(index + 1) % point_count]
            intersects = ((y1 > y) != (y2 > y)) and (
                x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-6) + x1
            )
            if intersects:
                inside = not inside
        return inside
