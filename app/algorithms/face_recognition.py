from __future__ import annotations

import logging
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from app.entities import FaceMatchResult, PersonProfile

logger = logging.getLogger(__name__)


def safe_imread(path: str | Path) -> np.ndarray | None:
    image_path = Path(path)
    if not image_path.exists():
        return None
    try:
        return cv2.imread(str(image_path))
    except FileNotFoundError:
        return None


class BaseFaceRecognizer:
    def __init__(self, people: list[PersonProfile]) -> None:
        self.people = {person.person_code: person for person in people}
        self.gallery: dict[str, list[np.ndarray]] = {}
        self.gallery_prototypes: dict[str, np.ndarray] = {}
        self.name = "base"

    def reload_gallery(self) -> None:
        raise NotImplementedError

    def recognize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> FaceMatchResult:
        raise NotImplementedError

    def _match_embedding(self, embedding: np.ndarray) -> tuple[str, float, float]:
        if not self.gallery:
            return "", 0.0, 0.0

        scored_candidates: list[tuple[float, str]] = []
        for person_code, references in self.gallery.items():
            reference_scores = sorted(
                (float(np.dot(embedding, reference)) for reference in references),
                reverse=True,
            )
            if not reference_scores:
                continue

            max_reference_score = reference_scores[0]
            fused_score = max_reference_score
            prototype = self.gallery_prototypes.get(person_code)
            if prototype is not None and len(reference_scores) > 1:
                top_k_count = min(2, len(reference_scores))
                mean_topk_score = sum(reference_scores[:top_k_count]) / top_k_count
                prototype_score = float(np.dot(embedding, prototype))
                fused_score = prototype_score * 0.50 + mean_topk_score * 0.30 + max_reference_score * 0.20

            scored_candidates.append((fused_score, person_code))

        if not scored_candidates:
            return "", 0.0, 0.0

        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_code = scored_candidates[0]
        second_best_score = scored_candidates[1][0] if len(scored_candidates) > 1 else 0.0
        return best_code, best_score, second_best_score

    def _set_gallery(self, gallery: dict[str, list[np.ndarray]]) -> None:
        self.gallery = gallery
        self.gallery_prototypes = {}

        for person_code, references in gallery.items():
            if not references:
                continue

            if len(references) == 1:
                self.gallery_prototypes[person_code] = references[0]
                continue

            prototype = np.mean(np.stack(references, axis=0), axis=0)
            norm = np.linalg.norm(prototype)
            if norm == 0:
                self.gallery_prototypes[person_code] = references[0]
                continue
            self.gallery_prototypes[person_code] = (prototype / norm).astype("float32")

    def _estimate_face_quality(
        self,
        image: np.ndarray,
        face_rect: tuple[int, int, int, int],
    ) -> float:
        x, y, width, height = [int(value) for value in face_rect]
        x = max(0, x)
        y = max(0, y)
        width = max(1, width)
        height = max(1, height)
        crop = image[y : y + height, x : x + width]
        if crop.size == 0:
            return 0.0

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        sharpness_score = min(1.0, laplacian_var / 180.0)
        size_score = min(1.0, min(gray.shape[:2]) / 80.0)
        brightness = float(gray.mean()) / 255.0
        brightness_score = max(0.0, 1.0 - abs(brightness - 0.58) / 0.58)
        quality_score = sharpness_score * 0.5 + size_score * 0.35 + brightness_score * 0.15
        return max(0.0, min(1.0, quality_score))


class OpenCVSFaceRecognizer(BaseFaceRecognizer):
    DETECTOR_URL = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx"
    )
    RECOGNIZER_URL = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx"
    )

    def __init__(
        self,
        people: list[PersonProfile],
        model_dir: str = "weights/opencv_face",
        cosine_threshold: float = 0.30,
        detector_score_threshold: float = 0.80,
        nms_threshold: float = 0.30,
        min_face_input_size: int = 320,
        expand_ratio: float = 0.35,
        onnx_provider: str = "auto",
    ) -> None:
        super().__init__(people)
        self.name = "opencv-sface-cpu"
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.detector_path = self._ensure_model_file(
            self.model_dir / "face_detection_yunet_2023mar.onnx",
            self.DETECTOR_URL,
        )
        self.recognizer_path = self._ensure_model_file(
            self.model_dir / "face_recognition_sface_2021dec.onnx",
            self.RECOGNIZER_URL,
        )
        self.cosine_threshold = cosine_threshold
        self.detector_score_threshold = detector_score_threshold
        self.nms_threshold = nms_threshold
        self.min_face_input_size = min_face_input_size
        self.expand_ratio = expand_ratio
        self.onnx_provider = str(onnx_provider or "auto").lower()
        self.ort_session = None
        self.ort_input_name = ""
        self.ort_output_name = ""
        self.ort_provider = ""

        self.face_detector = cv2.FaceDetectorYN_create(
            str(self.detector_path),
            "",
            (320, 320),
            self.detector_score_threshold,
            self.nms_threshold,
            5000,
        )
        self.face_recognizer = cv2.FaceRecognizerSF_create(str(self.recognizer_path), "")
        self._init_onnx_runtime()
        if self.ort_provider:
            provider_name = self.ort_provider.replace("ExecutionProvider", "").lower()
            self.name = f"opencv-sface-ort-{provider_name}"
        self.reload_gallery()

    def reload_gallery(self) -> None:
        gallery: dict[str, list[np.ndarray]] = {}
        for person in self.people.values():
            embeddings: list[np.ndarray] = []
            for image_path in person.face_images:
                image = safe_imread(image_path)
                if image is None or image.size == 0:
                    continue
                candidate = self._detect_best_face(image)
                if candidate is None:
                    continue
                embedding = self._extract_feature(candidate["image"], candidate["face"])
                if embedding is not None:
                    embeddings.append(embedding)
            if embeddings:
                gallery[person.person_code] = embeddings
        self._set_gallery(gallery)

    def recognize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> FaceMatchResult:
        roi, offset = self._extract_search_roi(frame, bbox)
        if roi is None:
            return FaceMatchResult(matched=False)

        candidate = self._detect_best_face(roi)
        if candidate is None:
            return FaceMatchResult(matched=False)

        detector_score = float(candidate["face"][4]) if len(candidate["face"]) > 4 else 0.0
        quality_score = self._estimate_face_quality(
            candidate["image"],
            tuple(int(value) for value in candidate["face"][:4]),
        )
        face_bbox = self._convert_face_bbox(candidate["face"], candidate["scale"], offset)
        if not self.gallery:
            return FaceMatchResult(
                matched=False,
                face_bbox=face_bbox,
                detector_score=detector_score,
                quality_score=quality_score,
            )

        embedding = self._extract_feature(candidate["image"], candidate["face"])
        if embedding is None:
            return FaceMatchResult(
                matched=False,
                face_bbox=face_bbox,
                detector_score=detector_score,
                quality_score=quality_score,
            )

        best_code, best_score, second_best_score = self._match_embedding(embedding)
        candidate_person = self.people.get(best_code) if best_code else None
        matched = bool(best_code and best_score >= self.cosine_threshold)
        person = candidate_person if matched else None
        return FaceMatchResult(
            matched=matched,
            score=best_score,
            person=person,
            face_bbox=face_bbox,
            candidate_person=candidate_person,
            second_best_score=second_best_score,
            detector_score=detector_score,
            quality_score=quality_score,
        )

    def _detect_best_face(self, image: np.ndarray) -> dict | None:
        if image is None or image.size == 0:
            return None

        height, width = image.shape[:2]
        if width == 0 or height == 0:
            return None

        scales = [1.0]
        if max(height, width) < self.min_face_input_size:
            scales.append(self.min_face_input_size / max(height, width))
        if max(height, width) < 180:
            scales.append(2.0)

        best_candidate: dict | None = None
        best_score = -1.0
        for scale in scales:
            if scale <= 1.0:
                processed = image
            else:
                processed = cv2.resize(
                    image,
                    (int(width * scale), int(height * scale)),
                    interpolation=cv2.INTER_CUBIC,
                )
            faces = self._detect_faces(processed)
            if faces is None or len(faces) == 0:
                continue

            face = max(
                faces,
                key=lambda item: float(item[4]) + 0.001 * float(item[2] * item[3]),
            )
            score = float(face[4]) + 0.001 * float(face[2] * face[3])
            if score > best_score:
                best_score = score
                best_candidate = {
                    "image": processed,
                    "face": face,
                    "scale": scale,
                }
        return best_candidate

    def _detect_faces(self, image: np.ndarray):
        self.face_detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.face_detector.detect(image)
        return faces

    def _extract_feature(self, image: np.ndarray, face: np.ndarray) -> np.ndarray | None:
        try:
            aligned_face = self.face_recognizer.alignCrop(image, face)
            if aligned_face is None or aligned_face.size == 0:
                return None
            if self.ort_session is not None:
                rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)
                blob = np.transpose(rgb, (2, 0, 1)).astype("float32", copy=False)
                blob = np.ascontiguousarray(blob[np.newaxis, ...])
                feature = self.ort_session.run([self.ort_output_name], {self.ort_input_name: blob})[0]
            else:
                feature = self.face_recognizer.feature(aligned_face)
        except Exception as exc:
            logger.debug("SFace 特征提取失败: %s", exc)
            return None
        if feature is None:
            return None
        vector = np.asarray(feature, dtype="float32").reshape(-1)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return None
        return vector / norm

    def _init_onnx_runtime(self) -> None:
        try:
            import onnxruntime as ort
        except Exception as exc:
            logger.info("ONNX Runtime 不可用，SFace 保持 CPU 路线: %s", exc)
            return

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
        available = ort.get_available_providers()
        providers = [provider for provider in ordered if provider in available]
        if not providers:
            return
        if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in providers:
            providers.append("CPUExecutionProvider")

        options = ort.SessionOptions()
        options.log_severity_level = 3
        try:
            self.ort_session = ort.InferenceSession(
                str(self.recognizer_path),
                sess_options=options,
                providers=providers,
            )
        except Exception as exc:
            logger.warning("ONNX Runtime SFace 初始化失败，继续使用 OpenCV CPU 特征提取: %s", exc)
            self.ort_session = None
            return
        self.ort_input_name = self.ort_session.get_inputs()[0].name
        self.ort_output_name = self.ort_session.get_outputs()[0].name
        self.ort_provider = self.ort_session.get_providers()[0]

    def _extract_search_roi(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> tuple[np.ndarray | None, tuple[int, int]]:
        x1, y1, x2, y2 = bbox
        height, width = frame.shape[:2]

        bbox_width = x2 - x1
        bbox_height = y2 - y1
        margin_x = int(bbox_width * self.expand_ratio)
        margin_y_top = int(bbox_height * self.expand_ratio)
        margin_y_bottom = int(bbox_height * self.expand_ratio * 0.35)

        left = max(0, x1 - margin_x)
        top = max(0, y1 - margin_y_top)
        right = min(width, x2 + margin_x)
        bottom = min(height, y2 + margin_y_bottom)

        roi = frame[top:bottom, left:right]
        if roi.size == 0:
            return None, (0, 0)
        return roi, (left, top)

    def _convert_face_bbox(
        self,
        face: np.ndarray,
        scale: float,
        offset: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        x, y, width, height = [float(value) for value in face[:4]]
        left = int(offset[0] + x / scale)
        top = int(offset[1] + y / scale)
        right = int(offset[0] + (x + width) / scale)
        bottom = int(offset[1] + (y + height) / scale)
        return left, top, right, bottom

    def _ensure_model_file(self, path: Path, url: str) -> Path:
        if path.exists() and path.stat().st_size > 0:
            return path

        logger.info("下载人脸模型: %s", url)
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url) as response, path.open("wb") as output:
            output.write(response.read())
        return path


class OpenCVMultiScaleFusionRecognizer(OpenCVSFaceRecognizer):
    def __init__(
        self,
        people: list[PersonProfile],
        model_dir: str = "weights/opencv_face",
        cosine_threshold: float = 0.30,
        detector_score_threshold: float = 0.80,
        nms_threshold: float = 0.30,
        min_face_input_size: int = 320,
        expand_ratio: float = 0.35,
        onnx_provider: str = "auto",
        runtime_scale_factors: list[float] | None = None,
        gallery_scale_factors: list[float] | None = None,
        scale_weights: list[float] | None = None,
        quality_weight_power: float = 1.2,
    ) -> None:
        self.runtime_scale_factors = self._normalize_scale_factors(runtime_scale_factors or [1.0, 1.12, 1.28])
        self.gallery_scale_factors = self._normalize_scale_factors(
            gallery_scale_factors or self.runtime_scale_factors
        )
        self.runtime_scale_weights = self._normalize_scale_weights(
            scale_weights or [0.64, 0.24, 0.12],
            len(self.runtime_scale_factors),
        )
        self.gallery_scale_weights = self._normalize_scale_weights(
            scale_weights or [0.64, 0.24, 0.12],
            len(self.gallery_scale_factors),
        )
        self.quality_weight_power = max(0.0, float(quality_weight_power))
        super().__init__(
            people,
            model_dir=model_dir,
            cosine_threshold=cosine_threshold,
            detector_score_threshold=detector_score_threshold,
            nms_threshold=nms_threshold,
            min_face_input_size=min_face_input_size,
            expand_ratio=expand_ratio,
            onnx_provider=onnx_provider,
        )
        provider_name = self.ort_provider.replace("ExecutionProvider", "").lower() if self.ort_provider else "cpu"
        self.name = f"opencv-sface-multiscale-{provider_name}"

    def reload_gallery(self) -> None:
        gallery: dict[str, list[np.ndarray]] = {}
        for person in self.people.values():
            embeddings: list[np.ndarray] = []
            for image_path in person.face_images:
                image = safe_imread(image_path)
                if image is None or image.size == 0:
                    continue
                candidate = self._detect_best_face(image)
                if candidate is None:
                    continue
                embedding = self._extract_multiscale_feature(
                    candidate["image"],
                    candidate["face"],
                    self.gallery_scale_factors,
                    self.gallery_scale_weights,
                )
                if embedding is not None:
                    embeddings.append(embedding)
            if embeddings:
                gallery[person.person_code] = embeddings
        self._set_gallery(gallery)

    def recognize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> FaceMatchResult:
        roi, offset = self._extract_search_roi(frame, bbox)
        if roi is None:
            return FaceMatchResult(matched=False)

        candidate = self._detect_best_face(roi)
        if candidate is None:
            return FaceMatchResult(matched=False)

        detector_score = float(candidate["face"][4]) if len(candidate["face"]) > 4 else 0.0
        quality_score = self._estimate_face_quality(
            candidate["image"],
            tuple(int(value) for value in candidate["face"][:4]),
        )
        face_bbox = self._convert_face_bbox(candidate["face"], candidate["scale"], offset)
        if not self.gallery:
            return FaceMatchResult(
                matched=False,
                face_bbox=face_bbox,
                detector_score=detector_score,
                quality_score=quality_score,
            )

        embedding = self._extract_multiscale_feature(
            candidate["image"],
            candidate["face"],
            self.runtime_scale_factors,
            self.runtime_scale_weights,
        )
        if embedding is None:
            return FaceMatchResult(
                matched=False,
                face_bbox=face_bbox,
                detector_score=detector_score,
                quality_score=quality_score,
            )

        best_code, best_score, second_best_score = self._match_embedding(embedding)
        candidate_person = self.people.get(best_code) if best_code else None
        matched = bool(best_code and best_score >= self.cosine_threshold)
        person = candidate_person if matched else None
        return FaceMatchResult(
            matched=matched,
            score=best_score,
            person=person,
            face_bbox=face_bbox,
            candidate_person=candidate_person,
            second_best_score=second_best_score,
            detector_score=detector_score,
            quality_score=quality_score,
        )

    def _extract_multiscale_feature(
        self,
        image: np.ndarray,
        face: np.ndarray,
        scale_factors: list[float],
        scale_weights: list[float],
    ) -> np.ndarray | None:
        base_face_rect = tuple(int(value) for value in face[:4])
        weighted_embeddings: list[tuple[np.ndarray, float]] = []

        base_embedding = self._extract_feature(image, face)
        if base_embedding is not None:
            base_quality = self._estimate_face_quality(image, base_face_rect)
            weighted_embeddings.append(
                (
                    base_embedding,
                    self._quality_weight(scale_weights[0], base_quality),
                )
            )

        for scale_index, scale_factor in enumerate(scale_factors[1:], start=1):
            crop = self._crop_face_context(image, base_face_rect, scale_factor)
            if crop is None or crop.size == 0:
                continue

            candidate = self._detect_best_face(crop)
            if candidate is None:
                continue

            embedding = self._extract_feature(candidate["image"], candidate["face"])
            if embedding is None:
                continue

            quality = self._estimate_face_quality(
                candidate["image"],
                tuple(int(value) for value in candidate["face"][:4]),
            )
            weighted_embeddings.append(
                (
                    embedding,
                    self._quality_weight(scale_weights[scale_index], quality),
                )
            )

        if not weighted_embeddings:
            return None

        return self._fuse_embeddings(weighted_embeddings)

    def _crop_face_context(
        self,
        image: np.ndarray,
        face_rect: tuple[int, int, int, int],
        scale_factor: float,
    ) -> np.ndarray | None:
        x, y, width, height = face_rect
        image_height, image_width = image.shape[:2]
        center_x = x + width / 2
        center_y = y + height / 2

        target_width = width * scale_factor
        target_height = height * scale_factor
        left = int(round(center_x - target_width / 2))
        right = int(round(center_x + target_width / 2))
        top = int(round(center_y - target_height * 0.58))
        bottom = int(round(center_y + target_height * 0.42))

        left = max(0, left)
        top = max(0, top)
        right = min(image_width, right)
        bottom = min(image_height, bottom)
        if right <= left or bottom <= top:
            return None
        return image[top:bottom, left:right]

    def _fuse_embeddings(self, weighted_embeddings: list[tuple[np.ndarray, float]]) -> np.ndarray | None:
        total_weight = sum(weight for _, weight in weighted_embeddings)
        if total_weight <= 0:
            return weighted_embeddings[0][0] if weighted_embeddings else None

        fused = sum(embedding * weight for embedding, weight in weighted_embeddings) / total_weight
        norm = np.linalg.norm(fused)
        if norm == 0:
            return None
        return (fused / norm).astype("float32")

    def _quality_weight(self, base_weight: float, quality_score: float) -> float:
        stable_quality = max(0.15, min(1.0, quality_score))
        return float(base_weight) * (stable_quality ** self.quality_weight_power)

    def _normalize_scale_factors(self, values: list[float]) -> list[float]:
        scale_factors: list[float] = []
        seen: set[float] = set()
        for raw_value in values:
            try:
                value = round(max(1.0, float(raw_value)), 3)
            except (TypeError, ValueError):
                continue
            if value in seen:
                continue
            seen.add(value)
            scale_factors.append(value)
        if not scale_factors:
            return [1.0]
        if scale_factors[0] != 1.0:
            scale_factors.insert(0, 1.0)
        return scale_factors

    def _normalize_scale_weights(self, values: list[float], target_length: int) -> list[float]:
        weights = [max(0.0, float(value)) for value in values[:target_length]]
        if not weights:
            weights = [1.0]
        while len(weights) < target_length:
            weights.append(weights[-1])
        if sum(weights) <= 0:
            return [1.0 for _ in range(target_length)]
        total = sum(weights)
        return [value / total for value in weights]


class TorchMultiScaleFaceRecognizer(OpenCVSFaceRecognizer):
    def __init__(
        self,
        people: list[PersonProfile],
        model_dir: str = "weights/opencv_face",
        cosine_threshold: float = 0.30,
        detector_score_threshold: float = 0.80,
        nms_threshold: float = 0.30,
        min_face_input_size: int = 320,
        expand_ratio: float = 0.35,
        onnx_provider: str = "auto",
        reid_weights_path: str = "weights/reid/multiscale_face_reid.pt",
        reid_input_size: int = 112,
        reid_embedding_dim: int = 256,
        reid_device: str = "auto",
        reid_use_imagenet_pretrained: bool = False,
    ) -> None:
        try:
            import torch

            from app.algorithms.multiscale_reid import (
                build_inference_transform,
                build_multiscale_reid_model,
                load_multiscale_reid_checkpoint,
                suggest_device,
            )
        except Exception as exc:
            raise RuntimeError(f"Torch 多尺度后端依赖不可用: {exc}") from exc

        self._torch = torch
        self.reid_input_size = int(reid_input_size)
        self.reid_embedding_dim = int(reid_embedding_dim)
        self.reid_weights_path = Path(reid_weights_path)
        self.reid_device = suggest_device(None if reid_device in {"", "auto"} else reid_device)
        self.reid_transform = build_inference_transform(self.reid_input_size)
        self.reid_model = build_multiscale_reid_model(
            num_classes=0,
            embedding_dim=self.reid_embedding_dim,
            input_size=self.reid_input_size,
            use_imagenet_pretrained=bool(reid_use_imagenet_pretrained),
        )
        self.reid_model.to(self.reid_device)
        self.reid_model.eval()

        if self.reid_weights_path.exists():
            checkpoint = load_multiscale_reid_checkpoint(self.reid_weights_path, self.reid_device)
            state_dict = checkpoint.get("model_state") or checkpoint.get("state_dict") or checkpoint
            current_state = self.reid_model.state_dict()
            compatible_state = {
                key: value
                for key, value in state_dict.items()
                if key in current_state and tuple(current_state[key].shape) == tuple(value.shape)
            }
            skipped_keys = [key for key in state_dict.keys() if key not in compatible_state]
            missing_keys, unexpected_keys = self.reid_model.load_state_dict(compatible_state, strict=False)
            if missing_keys:
                logger.info("多尺度 ReID 权重缺少字段: %s", ", ".join(missing_keys[:6]))
            if unexpected_keys:
                logger.info("多尺度 ReID 权重包含额外字段: %s", ", ".join(unexpected_keys[:6]))
            if skipped_keys:
                logger.info("多尺度 ReID 权重跳过不兼容字段: %s", ", ".join(skipped_keys[:6]))
        else:
            logger.warning("未找到多尺度 ReID 权重，将使用未训练骨架: %s", self.reid_weights_path)

        super().__init__(
            people,
            model_dir=model_dir,
            cosine_threshold=cosine_threshold,
            detector_score_threshold=detector_score_threshold,
            nms_threshold=nms_threshold,
            min_face_input_size=min_face_input_size,
            expand_ratio=expand_ratio,
            onnx_provider=onnx_provider,
        )
        suffix = self.reid_weights_path.name if self.reid_weights_path.exists() else "untrained"
        self.name = f"torch-msf-reid:{suffix}"

    def _extract_feature(self, image: np.ndarray, face: np.ndarray) -> np.ndarray | None:
        try:
            aligned_face = self.face_recognizer.alignCrop(image, face)
        except Exception as exc:
            logger.debug("Torch 多尺度人脸对齐失败: %s", exc)
            return None

        if aligned_face is None or aligned_face.size == 0:
            return None

        rgb = cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB)
        tensor = self.reid_transform(rgb).unsqueeze(0).to(self.reid_device)
        with self._torch.inference_mode():
            outputs = self.reid_model(tensor)
            embedding = outputs["embedding"].squeeze(0).detach().cpu().numpy().astype("float32")

        norm = np.linalg.norm(embedding)
        if norm == 0:
            return None
        return embedding / norm


class SimpleFaceRecognizer(BaseFaceRecognizer):
    def __init__(self, people: list[PersonProfile], match_threshold: float = 0.88) -> None:
        super().__init__(people)
        self.name = "opencv-haar-simple"
        self.match_threshold = match_threshold
        self.cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        self.reload_gallery()

    def reload_gallery(self) -> None:
        gallery: dict[str, list[np.ndarray]] = {}
        for person in self.people.values():
            embeddings: list[np.ndarray] = []
            for image_path in person.face_images:
                image = safe_imread(image_path)
                if image is None or image.size == 0:
                    continue
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
                if len(faces) > 0:
                    fx, fy, fw, fh = [int(value) for value in max(faces, key=lambda item: item[2] * item[3])]
                    face_crop = image[fy : fy + fh, fx : fx + fw]
                else:
                    face_crop = image
                embedding = self._extract_embedding(face_crop)
                if embedding is not None:
                    embeddings.append(embedding)
            if embeddings:
                gallery[person.person_code] = embeddings
        self._set_gallery(gallery)

    def recognize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> FaceMatchResult:
        x1, y1, x2, y2 = bbox
        height, width = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return FaceMatchResult(matched=False)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        if len(faces) == 0:
            return FaceMatchResult(matched=False)

        face = max(faces, key=lambda item: item[2] * item[3])
        fx, fy, fw, fh = [int(value) for value in face]
        face_bbox = (x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh)
        detector_score = 1.0
        quality_score = self._estimate_face_quality(roi, (fx, fy, fw, fh))
        if not self.gallery:
            return FaceMatchResult(
                matched=False,
                face_bbox=face_bbox,
                detector_score=detector_score,
                quality_score=quality_score,
            )

        face_crop = roi[fy : fy + fh, fx : fx + fw]
        embedding = self._extract_embedding(face_crop)
        if embedding is None:
            return FaceMatchResult(
                matched=False,
                face_bbox=face_bbox,
                detector_score=detector_score,
                quality_score=quality_score,
            )

        best_code, best_score, second_best_score = self._match_embedding(embedding)
        candidate_person = self.people.get(best_code) if best_code else None
        matched = bool(best_code and best_score >= self.match_threshold)
        person = candidate_person if matched else None
        return FaceMatchResult(
            matched=matched,
            score=best_score,
            person=person,
            face_bbox=face_bbox,
            candidate_person=candidate_person,
            second_best_score=second_best_score,
            detector_score=detector_score,
            quality_score=quality_score,
        )

    def _extract_embedding(self, image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        normalized = cv2.equalizeHist(gray)
        resized = cv2.resize(normalized, (32, 32))
        vector = resized.astype("float32").reshape(-1)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return None
        return vector / norm


def build_face_recognizer(config: dict, people: list[PersonProfile]) -> BaseFaceRecognizer:
    face_config = config.get("face", {})
    backend = face_config.get("backend", "auto")

    if backend == "torch_multiscale_reid":
        try:
            return TorchMultiScaleFaceRecognizer(
                people,
                model_dir=face_config.get("model_dir", "weights/opencv_face"),
                cosine_threshold=float(face_config.get("cosine_threshold", 0.30)),
                detector_score_threshold=float(face_config.get("detector_score_threshold", 0.80)),
                nms_threshold=float(face_config.get("nms_threshold", 0.30)),
                min_face_input_size=int(face_config.get("min_face_input_size", 320)),
                expand_ratio=float(face_config.get("expand_ratio", 0.35)),
                onnx_provider=str(face_config.get("onnx_provider", "auto")),
                reid_weights_path=face_config.get("reid_weights_path", "weights/reid/multiscale_face_reid.pt"),
                reid_input_size=int(face_config.get("reid_input_size", 112)),
                reid_embedding_dim=int(face_config.get("reid_embedding_dim", 256)),
                reid_device=str(face_config.get("reid_device", "auto")),
                reid_use_imagenet_pretrained=bool(face_config.get("reid_use_imagenet_pretrained", False)),
            )
        except Exception as exc:
            logger.warning("Torch 多尺度 ReID 初始化失败，回退到多尺度 SFace: %s", exc)

    if backend in {"auto", "multiscale_sface", "torch_multiscale_reid"}:
        try:
            return OpenCVMultiScaleFusionRecognizer(
                people,
                model_dir=face_config.get("model_dir", "weights/opencv_face"),
                cosine_threshold=float(face_config.get("cosine_threshold", 0.30)),
                detector_score_threshold=float(face_config.get("detector_score_threshold", 0.80)),
                nms_threshold=float(face_config.get("nms_threshold", 0.30)),
                min_face_input_size=int(face_config.get("min_face_input_size", 320)),
                expand_ratio=float(face_config.get("expand_ratio", 0.35)),
                onnx_provider=str(face_config.get("onnx_provider", "auto")),
                runtime_scale_factors=face_config.get("runtime_scale_factors", [1.0, 1.12, 1.28]),
                gallery_scale_factors=face_config.get("gallery_scale_factors", [1.0, 1.18, 1.35]),
                scale_weights=face_config.get("scale_weights", [0.64, 0.24, 0.12]),
                quality_weight_power=float(face_config.get("quality_weight_power", 1.2)),
            )
        except Exception as exc:
            logger.warning("多尺度 SFace 初始化失败，回退到单尺度 SFace: %s", exc)
            if backend == "multiscale_sface":
                logger.warning("由于已显式指定多尺度后端，当前继续尝试标准 SFace 后端")

    if backend in {"auto", "opencv_sface", "multiscale_sface", "torch_multiscale_reid"}:
        try:
            return OpenCVSFaceRecognizer(
                people,
                model_dir=face_config.get("model_dir", "weights/opencv_face"),
                cosine_threshold=float(face_config.get("cosine_threshold", 0.30)),
                detector_score_threshold=float(face_config.get("detector_score_threshold", 0.80)),
                nms_threshold=float(face_config.get("nms_threshold", 0.30)),
                min_face_input_size=int(face_config.get("min_face_input_size", 320)),
                expand_ratio=float(face_config.get("expand_ratio", 0.35)),
                onnx_provider=str(face_config.get("onnx_provider", "auto")),
            )
        except Exception as exc:
            logger.warning("OpenCV SFace 初始化失败，回退到简化识别器: %s", exc)
            if backend == "opencv_sface":
                raise

    return SimpleFaceRecognizer(
        people,
        match_threshold=float(face_config.get("match_threshold", 0.88)),
    )
