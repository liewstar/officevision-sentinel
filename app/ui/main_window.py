from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QCloseEvent, QImage, QPixmap, QResizeEvent
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import load_yaml_config
from app.ui.access_event_dialog import AccessEventDialog
from app.ui.face_library_dialog import FaceLibraryDialog
from app.ui.interaction_event_dialog import InteractionEventDialog
from app.ui.report_center_dialog import ReportCenterDialog
from app.ui.region_editor_dialog import RegionEditorDialog
from app.services.pipeline import SurveillancePipeline
from app.workers.video_worker import VideoWorker


PERSON_TYPE_LABELS = {
    "employee": "内部员工",
    "visitor": "访客",
    "unknown": "未知人员",
}

ALERT_LEVEL_LABELS = {
    "low": "低",
    "medium": "中",
    "high": "高",
}

ALERT_CODE_LABELS = {
    "DWELL_TIMEOUT": "停留超时",
    "RESTRICTED_ACCESS": "进入受限区域",
    "UNKNOWN_IN_OFFICE": "未知人员进入办公区",
    "AFTER_HOURS_ACTIVITY": "非工作时间活动",
    "ROLE_NOT_ALLOWED": "区域角色不匹配",
    "VISITOR_UNESCORTED": "访客未陪同",
}


class MainWindow(QMainWindow):
    def __init__(self, config_path: str = "config/config.yaml") -> None:
        super().__init__()
        self.config_path = config_path
        self.config = load_yaml_config(config_path)
        self.pipeline = SurveillancePipeline(config_path=config_path)
        self.worker: VideoWorker | None = None
        self._worker_token = 0
        self._current_pixmap: QPixmap | None = None
        self._current_image: QImage | None = None
        self._current_raw_image: QImage | None = None

        self.setWindowTitle(self.config.get("app", {}).get("title", "OfficeVision Sentinel"))
        self.resize(1600, 960)
        self._apply_styles()

        self.video_label = QLabel("请选择视频文件或启动摄像头")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet(
            "background:#0f172a;color:#e2e8f0;font-size:18px;border-radius:14px;padding:12px;"
        )
        self.video_label.setMinimumSize(960, 560)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.track_table = QTableWidget(0, 5)
        self.track_table.setHorizontalHeaderLabels(["轨迹ID", "姓名", "人员类型", "当前区域", "人脸框"])
        self._setup_track_table()

        self.alert_table = QTableWidget(0, 5)
        self.alert_table.setHorizontalHeaderLabels(["时间", "告警等级", "告警类型", "人员", "区域"])
        self._setup_alert_table()

        db_name = Path(self.config.get("storage", {}).get("db_path", "data/db/officevision_sentinel.db")).name
        self.backend_label = self._build_metric_label(f"检测器：{self.pipeline.detector_name}")
        self.gallery_label = self._build_metric_label(f"人脸库：{len(self.pipeline.face_recognizer.gallery)}")
        self.db_label = self._build_metric_label(f"数据库：{db_name}")
        self.source_label = self._build_metric_label("当前源：未启动")

        self._build_layout()
        self._create_status_bar()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background: #f3f6fb;
            }
            QWidget {
                font-family: Microsoft YaHei, Segoe UI, sans-serif;
                font-size: 13px;
                color: #0f172a;
            }
            QGroupBox {
                background: #ffffff;
                border: 1px solid #dbe4f0;
                border-radius: 14px;
                margin-top: 12px;
                font-weight: 600;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
            }
            QPushButton {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 10px;
                padding: 8px 16px;
                min-height: 18px;
            }
            QPushButton:hover {
                background: #eff6ff;
                border-color: #93c5fd;
            }
            QPushButton:pressed {
                background: #dbeafe;
            }
            QTableWidget {
                background: #ffffff;
                border: none;
                gridline-color: #edf2f7;
                alternate-background-color: #f8fbff;
            }
            QHeaderView::section {
                background: #f8fafc;
                border: none;
                border-bottom: 1px solid #e2e8f0;
                padding: 8px;
                font-weight: 600;
            }
            QLabel#metricLabel {
                background: #ffffff;
                border: 1px solid #dbe4f0;
                border-radius: 10px;
                padding: 8px 12px;
                color: #334155;
            }
            QLabel#titleLabel {
                font-size: 22px;
                font-weight: 700;
                color: #0f172a;
            }
            QLabel#subtitleLabel {
                color: #64748b;
                font-size: 13px;
            }
            """
        )

    def _build_layout(self) -> None:
        title_label = QLabel("OfficeVision Sentinel")
        title_label.setObjectName("titleLabel")
        subtitle_label = QLabel("实时监控、区域识别、轨迹追踪与告警联动")
        subtitle_label.setObjectName("subtitleLabel")

        title_layout = QVBoxLayout()
        title_layout.setSpacing(4)
        title_layout.addWidget(title_label)
        title_layout.addWidget(subtitle_label)

        open_video_button = QPushButton("打开本地视频")
        open_video_button.clicked.connect(self.open_video_file)

        open_camera_button = QPushButton("启动默认摄像头")
        open_camera_button.clicked.connect(self.open_camera)

        stop_button = QPushButton("停止处理")
        stop_button.clicked.connect(self.stop_worker)

        reload_gallery_button = QPushButton("重载人脸库")
        reload_gallery_button.clicked.connect(self.reload_face_gallery)

        manage_gallery_button = QPushButton("人脸库管理")
        manage_gallery_button.clicked.connect(self.open_face_library_manager)

        region_editor_button = QPushButton("区域绘制工具")
        region_editor_button.clicked.connect(self.open_region_editor)

        access_event_button = QPushButton("出入记录")
        access_event_button.clicked.connect(self.open_access_event_dialog)

        interaction_event_button = QPushButton("人员交集记录")
        interaction_event_button.clicked.connect(self.open_interaction_event_dialog)

        report_center_button = QPushButton("档案与报表")
        report_center_button.clicked.connect(self.open_report_center_dialog)

        action_layout = QHBoxLayout()
        action_layout.setSpacing(10)
        action_layout.addWidget(open_video_button)
        action_layout.addWidget(open_camera_button)
        action_layout.addWidget(stop_button)
        action_layout.addWidget(reload_gallery_button)
        action_layout.addWidget(manage_gallery_button)
        action_layout.addWidget(region_editor_button)
        action_layout.addWidget(access_event_button)
        action_layout.addWidget(interaction_event_button)
        action_layout.addWidget(report_center_button)
        action_layout.addStretch(1)

        metrics_layout = QHBoxLayout()
        metrics_layout.setSpacing(10)
        metrics_layout.addWidget(self.source_label)
        metrics_layout.addWidget(self.backend_label)
        metrics_layout.addWidget(self.gallery_label)
        metrics_layout.addWidget(self.db_label)
        metrics_layout.addStretch(1)

        header_layout = QVBoxLayout()
        header_layout.setSpacing(12)
        header_layout.addLayout(title_layout)
        header_layout.addLayout(action_layout)
        header_layout.addLayout(metrics_layout)

        video_group = QGroupBox("实时监控画面")
        video_layout = QVBoxLayout(video_group)
        video_layout.setContentsMargins(12, 16, 12, 12)
        video_layout.addWidget(self.video_label)

        track_group = QGroupBox("实时轨迹")
        track_layout = QVBoxLayout(track_group)
        track_layout.setContentsMargins(10, 16, 10, 10)
        track_layout.addWidget(self.track_table)

        alert_group = QGroupBox("最近告警")
        alert_layout = QVBoxLayout(alert_group)
        alert_layout.setContentsMargins(10, 16, 10, 10)
        alert_layout.addWidget(self.alert_table)

        bottom_splitter = QSplitter(Qt.Horizontal)
        bottom_splitter.setChildrenCollapsible(False)
        bottom_splitter.addWidget(track_group)
        bottom_splitter.addWidget(alert_group)
        bottom_splitter.setStretchFactor(0, 1)
        bottom_splitter.setStretchFactor(1, 1)
        bottom_splitter.setSizes([780, 780])

        main_splitter = QSplitter(Qt.Vertical)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.addWidget(video_group)
        main_splitter.addWidget(bottom_splitter)
        main_splitter.setStretchFactor(0, 4)
        main_splitter.setStretchFactor(1, 2)
        main_splitter.setSizes([610, 290])

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(16, 16, 16, 12)
        root_layout.setSpacing(14)
        root_layout.addLayout(header_layout)
        root_layout.addWidget(main_splitter)
        self.setCentralWidget(root)

    def _create_status_bar(self) -> None:
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.statusBar().showMessage("系统已就绪")

    def _build_metric_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("metricLabel")
        label.setToolTip(text)
        return label

    def _setup_track_table(self) -> None:
        self._setup_table_common(self.track_table)
        header = self.track_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

    def _setup_alert_table(self) -> None:
        self._setup_table_common(self.alert_table)
        header = self.alert_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

    def _setup_table_common(self, table: QTableWidget) -> None:
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setWordWrap(False)
        table.setShowGrid(False)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(34)
        table.setMinimumHeight(220)
        table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)

    def open_video_file(self) -> None:
        default_dir = str(Path.cwd())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频文件",
            default_dir,
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if file_path:
            self.start_worker(file_path)

    def open_camera(self) -> None:
        camera_source = self.config.get("video", {}).get("default_source", 0)
        self.start_worker(camera_source)

    def start_worker(self, source) -> None:
        self.stop_worker()
        self._worker_token += 1
        worker_token = self._worker_token
        self.worker = VideoWorker(self.pipeline, source)
        self.worker.raw_frame_ready.connect(
            lambda image, token=worker_token: self._dispatch_worker_signal(token, self.update_raw_frame, image)
        )
        self.worker.frame_ready.connect(
            lambda image, token=worker_token: self._dispatch_worker_signal(token, self.update_frame, image)
        )
        self.worker.tracks_ready.connect(
            lambda tracks, token=worker_token: self._dispatch_worker_signal(token, self.update_tracks, tracks)
        )
        self.worker.alerts_ready.connect(
            lambda alerts, token=worker_token: self._dispatch_worker_signal(token, self.update_alerts, alerts)
        )
        self.worker.status_ready.connect(
            lambda message, token=worker_token: self._dispatch_worker_signal(token, self.statusBar().showMessage, message)
        )
        self.worker.error_occurred.connect(
            lambda message, token=worker_token: self._dispatch_worker_signal(token, self.show_error, message)
        )
        self.worker.start()
        self.statusBar().showMessage(f"正在启动：{self._format_source(source)}")
        self.source_label.setText(f"当前源：{self._format_source(source)}")
        self.source_label.setToolTip(str(source))

    def stop_worker(self) -> None:
        self._worker_token += 1
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.stop()
            worker.deleteLater()
            self.statusBar().showMessage("视频处理已停止")
        self._current_pixmap = None
        self._current_image = None
        self._current_raw_image = None
        self.video_label.clear()
        self.video_label.setText("视频处理已停止")
        self.track_table.setRowCount(0)
        self.source_label.setText("当前源：未启动")
        self.source_label.setToolTip("当前源：未启动")

    def _dispatch_worker_signal(self, token: int, callback, *args) -> None:
        if token != self._worker_token:
            return
        callback(*args)

    def reload_face_gallery(self) -> None:
        gallery_size = self.pipeline.reload_face_gallery()
        self.gallery_label.setText(f"人脸库：{gallery_size}")
        self.gallery_label.setToolTip(f"人脸库：{gallery_size}")
        self.statusBar().showMessage(f"人脸库已重载，当前有效身份数：{gallery_size}")

    def open_face_library_manager(self) -> None:
        people_config_path = self.config.get("face", {}).get("people_config", "config/people.yaml")
        dialog = FaceLibraryDialog(
            people_config_path=people_config_path,
            on_saved=self.reload_face_gallery,
            parent=self,
        )
        dialog.exec_()

    def open_region_editor(self) -> None:
        dialog = RegionEditorDialog(
            config_path=self.config_path,
            current_image=self._current_raw_image or self._current_image,
            on_saved=self.reload_regions,
            parent=self,
        )
        dialog.exec_()

    def open_access_event_dialog(self) -> None:
        dialog = AccessEventDialog(
            fetch_events=lambda: self.pipeline.list_recent_access_events(limit=200),
            parent=self,
        )
        dialog.exec_()

    def open_interaction_event_dialog(self) -> None:
        dialog = InteractionEventDialog(
            fetch_events=lambda: self.pipeline.list_recent_interaction_events(limit=200),
            parent=self,
        )
        dialog.exec_()

    def open_report_center_dialog(self) -> None:
        dialog = ReportCenterDialog(self.pipeline, parent=self)
        dialog.exec_()

    def reload_regions(self) -> None:
        region_count = self.pipeline.reload_region_config()
        self.config = load_yaml_config(self.config_path)
        self.statusBar().showMessage(f"区域配置已重载，当前区域数：{region_count}")

    def update_frame(self, image) -> None:
        self._current_image = image
        self._current_pixmap = QPixmap.fromImage(image)
        self._refresh_video_pixmap()

    def update_raw_frame(self, image) -> None:
        self._current_raw_image = image

    def update_tracks(self, tracks) -> None:
        self.track_table.setRowCount(len(tracks))
        for row, track in enumerate(tracks):
            if track.face_bbox is not None:
                bbox_text = f"({track.face_bbox[0]},{track.face_bbox[1]})-({track.face_bbox[2]},{track.face_bbox[3]})"
            else:
                bbox_text = "-"
            values = [
                f"T{track.track_id}",
                track.person_name,
                self._format_person_type(track.person_type),
                track.current_region or "-",
                bbox_text,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                item.setTextAlignment(Qt.AlignCenter)
                self.track_table.setItem(row, column, item)

    def update_alerts(self, alerts) -> None:
        for alert in reversed(alerts):
            self.alert_table.insertRow(0)
            values = [
                alert.created_at.strftime("%H:%M:%S"),
                self._format_alert_level(alert.alert_level),
                self._format_alert_code(alert.alert_code),
                alert.person_name,
                alert.region_name,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                item.setTextAlignment(Qt.AlignCenter)
                self.alert_table.setItem(0, column, item)
        while self.alert_table.rowCount() > 50:
            self.alert_table.removeRow(self.alert_table.rowCount() - 1)

    def show_error(self, message: str) -> None:
        QMessageBox.critical(self, "运行错误", message)
        self.statusBar().showMessage(message)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refresh_video_pixmap()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.stop_worker()
        self.pipeline.close()
        event.accept()

    def _refresh_video_pixmap(self) -> None:
        if self._current_pixmap is None:
            return
        scaled = self._current_pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.FastTransformation,
        )
        self.video_label.setPixmap(scaled)

    def _format_source(self, source) -> str:
        if isinstance(source, int):
            return f"摄像头 {source}"
        source_path = Path(str(source))
        return source_path.name or str(source)

    def _format_person_type(self, person_type: str) -> str:
        return PERSON_TYPE_LABELS.get(person_type, person_type)

    def _format_alert_level(self, alert_level: str) -> str:
        return ALERT_LEVEL_LABELS.get(alert_level, alert_level)

    def _format_alert_code(self, alert_code: str) -> str:
        return ALERT_CODE_LABELS.get(alert_code, alert_code)
