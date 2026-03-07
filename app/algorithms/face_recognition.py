from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.entities import FaceMatchResult, PersonProfile


class SimpleFaceRecognizer:
    def __init__(self, people: list[PersonProfile], match_threshold: float = 0.88) -> None:
        self.people = {person.person_code: person for person in people}
        self.match_threshold = match_threshold
        self.cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        self.gallery: dict[str, np.ndarray] = {}
        self.reload_gallery()

    def reload_gallery(self) -> None:
        gallery: dict[str, np.ndarray] = {}
        for person in self.people.values():
            embeddings: list[np.ndarray] = []
            for image_path in person.face_images:
                path = Path(image_path)
                if not path.exists():
                    continue
                image = cv2.imread(str(path))
                if image is None:
                    continue
                embedding = self._extract_embedding(image)
                if embedding is not None:
                    embeddings.append(embedding)
            if embeddings:
                mean_embedding = np.mean(embeddings, axis=0)
                norm = np.linalg.norm(mean_embedding)
                if norm > 0:
                    gallery[person.person_code] = mean_embedding / norm
        self.gallery = gallery

    def recognize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> FaceMatchResult:
        if not self.gallery:
            return FaceMatchResult(matched=False)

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
        face_crop = roi[fy : fy + fh, fx : fx + fw]
        embedding = self._extract_embedding(face_crop)
        if embedding is None:
            return FaceMatchResult(matched=False)

        best_code = ""
        best_score = -1.0
        for person_code, reference in self.gallery.items():
            score = float(np.dot(embedding, reference))
            if score > best_score:
                best_score = score
                best_code = person_code

        if not best_code or best_score < self.match_threshold:
            return FaceMatchResult(matched=False, score=best_score)

        person = self.people[best_code]
        return FaceMatchResult(
            matched=True,
            score=best_score,
            person=person,
            face_bbox=(x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh),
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

