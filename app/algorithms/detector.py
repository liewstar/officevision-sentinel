from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from app.entities import Detection

logger = logging.getLogger(__name__)


class BasePersonDetector:
    name = "base"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        raise NotImplementedError


class YOLOPersonDetector(BasePersonDetector):
    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        conf: float = 0.35,
        runtime: str = "auto",
        onnx_provider: str = "auto",
        input_size: int = 640,
        nms_iou: float = 0.50,
    ) -> None:
        from ultralytics import YOLO

        self.conf = conf
        self.model_name = model_name
        self.runtime = str(runtime or "auto").lower()
        self.onnx_provider = str(onnx_provider or "auto").lower()
        self.input_size = max(320, int(input_size))
        self.nms_iou = float(nms_iou)

        self.model = None
        self.predict_device = "cpu"
        self.ort_session = None
        self.ort_input_name = ""
        self.ort_output_names: list[str] = []

        if self.runtime in {"auto", "onnxruntime"}:
            try:
                import onnxruntime as ort

                onnx_model_path = self._ensure_onnx_model(YOLO)
                providers = self._resolve_onnx_providers(ort.get_available_providers())
                self.ort_session = ort.InferenceSession(str(onnx_model_path), providers=providers)
                self.ort_input_name = self.ort_session.get_inputs()[0].name
                self.ort_output_names = [output.name for output in self.ort_session.get_outputs()]
                self.name = f"onnxruntime:{onnx_model_path.name}[{providers[0]}]"
                return
            except Exception as exc:
                logger.warning("ONNX Runtime 检测器初始化失败，回退到 Ultralytics: %s", exc)
                if self.runtime == "onnxruntime":
                    raise

        self.model = YOLO(model_name)
        self.predict_device = self._resolve_torch_device()
        self.name = f"ultralytics:{Path(model_name).name}[{self.predict_device}]"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.ort_session is not None:
            return self._detect_with_onnxruntime(frame)

        results = self.model.predict(
            frame,
            conf=self.conf,
            classes=[0],
            verbose=False,
            device=self.predict_device,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        for box in results[0].boxes:
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            confidence = float(box.conf[0])
            detections.append(Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence))
        return detections

    def _resolve_torch_device(self):
        import torch

        if torch.cuda.is_available():
            return 0
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        try:
            import torch_directml

            return torch_directml.device()
        except Exception:
            return "cpu"

    def _resolve_onnx_providers(self, available: list[str]) -> list[str]:
        provider_order = {
            "auto": [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CoreMLExecutionProvider",
                "OpenVINOExecutionProvider",
                "CPUExecutionProvider",
            ],
            "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
            "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
            "openvino": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            "cpu": ["CPUExecutionProvider"],
        }
        ordered = provider_order.get(self.onnx_provider, provider_order["auto"])
        providers = [provider for provider in ordered if provider in available]
        if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in providers:
            providers.append("CPUExecutionProvider")
        if not providers:
            raise RuntimeError("当前环境未检测到可用 ONNX Runtime Provider")
        return providers

    def _ensure_onnx_model(self, yolo_cls):
        model_path = Path(self.model_name)
        if model_path.suffix.lower() == ".onnx":
            return model_path

        onnx_path = model_path.with_name(f"{model_path.stem}_{self.input_size}.onnx")
        if onnx_path.exists() and onnx_path.stat().st_size > 0:
            return onnx_path

        logger.info("首次运行导出 ONNX 检测模型: %s -> %s", model_path, onnx_path)
        exporter = yolo_cls(str(model_path))
        exported = exporter.export(format="onnx", imgsz=self.input_size, simplify=False, opset=17)
        exported_path = Path(str(exported))
        if not exported_path.exists():
            raise RuntimeError(f"ONNX 模型导出失败: {exported_path}")
        if exported_path != onnx_path:
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            if onnx_path.exists():
                onnx_path.unlink()
            exported_path.replace(onnx_path)
        return onnx_path

    def _detect_with_onnxruntime(self, frame: np.ndarray) -> list[Detection]:
        image_height, image_width = frame.shape[:2]
        ratio = min(self.input_size / image_width, self.input_size / image_height)
        resized_width = int(round(image_width * ratio))
        resized_height = int(round(image_height * ratio))
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

        pad_width = self.input_size - resized_width
        pad_height = self.input_size - resized_height
        pad_left = pad_width // 2
        pad_right = pad_width - pad_left
        pad_top = pad_height // 2
        pad_bottom = pad_height - pad_top
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        blob = padded[:, :, ::-1].transpose(2, 0, 1)
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
        blob = blob[np.newaxis, ...]

        predictions = self.ort_session.run(self.ort_output_names, {self.ort_input_name: blob})[0]
        if predictions.ndim == 2:
            predictions = predictions[np.newaxis, ...]
        if predictions.ndim != 3:
            return []
        if predictions.shape[1] < predictions.shape[2]:
            predictions = np.transpose(predictions, (0, 2, 1))

        prediction = predictions[0]
        if prediction.shape[1] <= 4:
            return []

        if prediction.shape[1] <= 6:
            boxes_xyxy = prediction[:, :4]
            scores = prediction[:, 4]
            labels = prediction[:, 5] if prediction.shape[1] > 5 else np.zeros((prediction.shape[0],), dtype=np.int32)
            selected = np.where((scores >= self.conf) & (labels.astype(np.int32) == 0))[0]
            if selected.size == 0:
                return []
            keep_indices = selected.tolist()
            boxes = boxes_xyxy
        else:
            class_scores = prediction[:, 4:]
            person_scores = class_scores[:, 0]
            selected = np.where(person_scores >= self.conf)[0]
            if selected.size == 0:
                return []
            boxes_xywh = prediction[selected, :4]
            scores = person_scores[selected]
            boxes = np.empty_like(boxes_xywh)
            boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
            boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
            boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
            boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

            nms_boxes = np.column_stack(
                (
                    boxes[:, 0],
                    boxes[:, 1],
                    np.maximum(1.0, boxes[:, 2] - boxes[:, 0]),
                    np.maximum(1.0, boxes[:, 3] - boxes[:, 1]),
                )
            ).tolist()
            nms_indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.conf, self.nms_iou)
            if len(nms_indices) == 0:
                return []
            keep_indices = (
                [int(index[0]) for index in nms_indices]
                if isinstance(nms_indices[0], (list, tuple, np.ndarray))
                else [int(index) for index in nms_indices]
            )

        detections: list[Detection] = []
        for index in keep_indices:
            x1, y1, x2, y2 = boxes[index]
            x1 = int(max(0, min(image_width - 1, round((x1 - pad_left) / ratio))))
            y1 = int(max(0, min(image_height - 1, round((y1 - pad_top) / ratio))))
            x2 = int(max(0, min(image_width - 1, round((x2 - pad_left) / ratio))))
            y2 = int(max(0, min(image_height - 1, round((y2 - pad_top) / ratio))))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=float(scores[index])))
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
    runtime = detector_config.get("runtime", "auto")
    onnx_provider = detector_config.get("onnx_provider", "auto")
    input_size = int(detector_config.get("input_size", 640))
    nms_iou = float(detector_config.get("nms_iou", 0.50))

    if backend in {"auto", "yolo"}:
        try:
            return YOLOPersonDetector(
                model_name=model_name,
                conf=conf,
                runtime=runtime,
                onnx_provider=onnx_provider,
                input_size=input_size,
                nms_iou=nms_iou,
            )
        except Exception as exc:
            logger.warning("YOLO 初始化失败，回退到 HOG: %s", exc)
            if backend == "yolo":
                raise

    return HogPersonDetector()
