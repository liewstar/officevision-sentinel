from __future__ import annotations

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

    def run(self) -> None:
        self._running = True
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            self.error_occurred.emit(f"无法打开视频源: {self.source}")
            return

        fps = capture.get(cv2.CAP_PROP_FPS)
        delay_ms = int(1000 / fps) if fps and fps > 0 else 40

        while self._running:
            ok, frame = capture.read()
            if not ok:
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
                f"检测器: {status['detector']} | "
                f"人脸库: {status['gallery_size']}"
            )
            self.status_ready.emit(status_text)
            self.msleep(max(1, delay_ms))

        capture.release()
        self._running = False

    def stop(self) -> None:
        self._running = False
        self.wait(1500)

    def _to_qimage(self, frame) -> QImage:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        return QImage(rgb.data, width, height, bytes_per_line, QImage.Format_RGB888).copy()
