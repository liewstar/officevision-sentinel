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
        self.name = "base"

    def reload_gallery(self) -> None:
        raise NotImplementedError

    def recognize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> FaceMatchResult:
        raise NotImplementedError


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
    ) -> None:
        super().__init__(people)
        self.name = "opencv-sface"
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

        self.face_detector = cv2.FaceDetectorYN_create(
            str(self.detector_path),
            "",
            (320, 320),
            self.detector_score_threshold,
            self.nms_threshold,
            5000,
        )
        self.face_recognizer = cv2.FaceRecognizerSF_create(str(self.recognizer_path), "")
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
        self.gallery = gallery

    def recognize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> FaceMatchResult:
        roi, offset = self._extract_search_roi(frame, bbox)
        if roi is None:
            return FaceMatchResult(matched=False)

        candidate = self._detect_best_face(roi)
        if candidate is None:
            return FaceMatchResult(matched=False)

        face_bbox = self._convert_face_bbox(candidate["face"], candidate["scale"], offset)
        if not self.gallery:
            return FaceMatchResult(matched=False, face_bbox=face_bbox)

        embedding = self._extract_feature(candidate["image"], candidate["face"])
        if embedding is None:
            return FaceMatchResult(matched=False, face_bbox=face_bbox)

        best_code = ""
        best_score = -1.0
        for person_code, references in self.gallery.items():
            score = max(float(np.dot(embedding, reference)) for reference in references)
            if score > best_score:
                best_score = score
                best_code = person_code

        if not best_code or best_score < self.cosine_threshold:
            return FaceMatchResult(matched=False, score=best_score, face_bbox=face_bbox)

        person = self.people[best_code]
        return FaceMatchResult(
            matched=True,
            score=best_score,
            person=person,
            face_bbox=face_bbox,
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
                if image is None:
                    continue
                embedding = self._extract_embedding(image)
                if embedding is not None:
                    embeddings.append(embedding)
            if embeddings:
                gallery[person.person_code] = embeddings
        self.gallery = gallery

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
        if not self.gallery:
            return FaceMatchResult(matched=False, face_bbox=face_bbox)

        face_crop = roi[fy : fy + fh, fx : fx + fw]
        embedding = self._extract_embedding(face_crop)
        if embedding is None:
            return FaceMatchResult(matched=False, face_bbox=face_bbox)

        best_code = ""
        best_score = -1.0
        for person_code, references in self.gallery.items():
            score = max(float(np.dot(embedding, reference)) for reference in references)
            if score > best_score:
                best_score = score
                best_code = person_code

        if not best_code or best_score < self.match_threshold:
            return FaceMatchResult(matched=False, score=best_score, face_bbox=face_bbox)

        person = self.people[best_code]
        return FaceMatchResult(
            matched=True,
            score=best_score,
            person=person,
            face_bbox=face_bbox,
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

    if backend in {"auto", "opencv_sface"}:
        try:
            return OpenCVSFaceRecognizer(
                people,
                model_dir=face_config.get("model_dir", "weights/opencv_face"),
                cosine_threshold=float(face_config.get("cosine_threshold", 0.30)),
                detector_score_threshold=float(face_config.get("detector_score_threshold", 0.80)),
                nms_threshold=float(face_config.get("nms_threshold", 0.30)),
                min_face_input_size=int(face_config.get("min_face_input_size", 320)),
                expand_ratio=float(face_config.get("expand_ratio", 0.35)),
            )
        except Exception as exc:
            logger.warning("OpenCV SFace 初始化失败，回退到简化识别器: %s", exc)
            if backend == "opencv_sface":
                raise

    return SimpleFaceRecognizer(
        people,
        match_threshold=float(face_config.get("match_threshold", 0.88)),
    )
