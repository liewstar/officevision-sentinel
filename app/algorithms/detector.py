from __future__ import annotations

import logging

import cv2
import numpy as np

from app.entities import Detection

logger = logging.getLogger(__name__)


class BasePersonDetector:
    name = "base"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        raise NotImplementedError


class YOLOPersonDetector(BasePersonDetector):
    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.35) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.conf = conf
        self.name = f"ultralytics:{model_name}"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(frame, conf=self.conf, classes=[0], verbose=False)
        detections: list[Detection] = []
        if not results:
            return detections
        for box in results[0].boxes:
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            confidence = float(box.conf[0])
            detections.append(Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence))
        return detections


class HogPersonDetector(BasePersonDetector):
    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.name = "opencv-hog"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        rects, weights = self.hog.detectMultiScale(
            frame,
            winStride=(4, 4),
            padding=(8, 8),
            scale=1.05,
        )
        detections: list[Detection] = []
        if len(rects) == 0:
            return detections
        weights = weights.flatten() if hasattr(weights, "flatten") else weights
        for (x, y, width, height), weight in zip(rects, weights):
            if float(weight) < 0.25:
                continue
            detections.append(
                Detection(
                    x1=int(x),
                    y1=int(y),
                    x2=int(x + width),
                    y2=int(y + height),
                    confidence=float(weight),
                )
            )
        return detections


def build_person_detector(config: dict) -> BasePersonDetector:
    detector_config = config.get("detector", {})
    backend = detector_config.get("backend", "auto")
    model_name = detector_config.get("model", "yolov8n.pt")
    conf = float(detector_config.get("confidence", 0.35))

    if backend in {"auto", "yolo"}:
        try:
            return YOLOPersonDetector(model_name=model_name, conf=conf)
        except Exception as exc:
            logger.warning("YOLO 初始化失败，回退到 HOG: %s", exc)
            if backend == "yolo":
                raise

    return HogPersonDetector()

