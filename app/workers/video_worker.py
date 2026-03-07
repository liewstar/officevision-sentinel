from __future__ import annotations

import os
from datetime import datetime

import cv2
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from app.config import normalize_video_source


class VideoWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    raw_frame_ready = pyqtSignal(QImage)
    tracks_ready = pyqtSignal(object)
    alerts_ready = pyqtSignal(object)
    status_ready = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, pipeline, source) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.source = normalize_video_source(source)
        self._running = False
        self._capture = None

    def run(self) -> None:
        self._running = True
        self._capture = self._open_capture()
        if self._capture is None or not self._capture.isOpened():
            self._running = False
            if not self.isInterruptionRequested():
                self.error_occurred.emit(f"无法打开视频源: {self.source}")
            return

        fps = self._capture.get(cv2.CAP_PROP_FPS)
        delay_ms = int(1000 / fps) if fps and fps > 0 else 40

        try:
            while self._running and not self.isInterruptionRequested():
                ok, frame = self._capture.read()
                if not ok:
                    break
                if not self._running or self.isInterruptionRequested():
                    break

                raw_image = self._to_qimage(frame)
                annotated, tracks, alerts, status = self.pipeline.process_frame(frame)
                image = self._to_qimage(annotated)
                self.raw_frame_ready.emit(raw_image)
                self.frame_ready.emit(image)
                self.tracks_ready.emit(tracks)
                if alerts:
                    self.alerts_ready.emit(alerts)

                status_text = (
                    f"时间: {datetime.now().strftime('%H:%M:%S')} | "
                    f"帧: {status['frame_index']} | "
                    f"目标数: {status['track_count']} | "
                    f"已识别: {status.get('recognized_track_count', 0)} | "
                    f"检测器: {status['detector']} | "
                    f"识别后端: {status.get('face_backend', '-')} | "
                    f"人脸库: {status['gallery_size']}"
                )
                self.status_ready.emit(status_text)
                self.msleep(max(1, delay_ms))
        finally:
            if self._capture is not None:
                self._capture.release()
                self._capture = None
            self._running = False

    def stop(self) -> None:
        self._running = False
        self.requestInterruption()
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self.wait(3000)

    def _open_capture(self):
        candidates: list[tuple[object, int | None]] = []

        if os.name == "nt" and isinstance(self.source, int):
            if hasattr(cv2, "CAP_DSHOW"):
                candidates.append((self.source, cv2.CAP_DSHOW))
            if hasattr(cv2, "CAP_MSMF"):
                candidates.append((self.source, cv2.CAP_MSMF))
        candidates.append((self.source, None))

        for source, backend in candidates:
            if self.isInterruptionRequested() or not self._running:
                return None

            capture = cv2.VideoCapture(source, backend) if backend is not None else cv2.VideoCapture(source)
            if not capture.isOpened():
                capture.release()
                continue

            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if isinstance(source, int) and hasattr(cv2, "CAP_PROP_FOURCC"):
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            return capture

        return None

    def _to_qimage(self, frame) -> QImage:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        return QImage(rgb.data, width, height, bytes_per_line, QImage.Format_RGB888).copy()
