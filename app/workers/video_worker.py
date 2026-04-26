from __future__ import annotations

import os
import time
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
        video_config = self.pipeline.config.get("video", {})
        self.process_width = max(0, int(video_config.get("process_width", 1280)))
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

        source_fps = self._capture.get(cv2.CAP_PROP_FPS)
        frame_interval_ms = int(1000 / source_fps) if source_fps and source_fps > 0 else 33
        frame_counter = 0
        fps_counter = 0
        realtime_fps = 0.0
        fps_window_start = time.perf_counter()
        last_track_emit_at = 0.0
        last_status_emit_at = 0.0

        try:
            while self._running and not self.isInterruptionRequested():
                loop_start = time.perf_counter()
                ok, frame = self._capture.read()
                if not ok:
                    break
                if not self._running or self.isInterruptionRequested():
                    break

                process_frame = frame
                if self.process_width > 0 and frame.shape[1] > self.process_width:
                    resized_height = int(round(frame.shape[0] * self.process_width / frame.shape[1]))
                    process_frame = cv2.resize(frame, (self.process_width, resized_height), interpolation=cv2.INTER_LINEAR)

                annotated, tracks, alerts, status = self.pipeline.process_frame(process_frame)
                process_elapsed_ms = (time.perf_counter() - loop_start) * 1000
                image = self._to_qimage(annotated)
                self.frame_ready.emit(image)
                frame_counter += 1

                if frame_counter % 3 == 0:
                    self.raw_frame_ready.emit(self._to_qimage(process_frame))

                now = time.perf_counter()
                fps_counter += 1
                fps_window_elapsed = now - fps_window_start
                if fps_window_elapsed >= 1.0:
                    realtime_fps = fps_counter / fps_window_elapsed
                    fps_counter = 0
                    fps_window_start = now

                if now - last_track_emit_at >= 0.20:
                    self.tracks_ready.emit(tracks)
                    last_track_emit_at = now

                if alerts:
                    self.alerts_ready.emit(alerts)

                if now - last_status_emit_at >= 0.25:
                    status_text = (
                        f"时间: {datetime.now().strftime('%H:%M:%S')} | "
                        f"FPS: {realtime_fps:.1f} | "
                        f"累计帧: {status['frame_index']} | "
                        f"目标数: {status['track_count']} | "
                        f"已识别: {status.get('recognized_track_count', 0)} | "
                        f"检测器: {status['detector']} | "
                        f"识别后端: {status.get('face_backend', '-')} | "
                        f"人脸库: {status['gallery_size']} | "
                        f"耗时: {process_elapsed_ms:.1f}ms"
                    )
                    self.status_ready.emit(status_text)
                    last_status_emit_at = now

                sleep_ms = int(frame_interval_ms - process_elapsed_ms)
                if sleep_ms > 0:
                    self.msleep(sleep_ms)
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
