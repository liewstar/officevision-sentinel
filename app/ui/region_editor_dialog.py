from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QPoint, QRect, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygon
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import load_yaml_config, save_yaml_config


REGION_TYPE_TEXT = {
    "entry": "入口区域",
    "office": "办公区域",
    "restricted": "受限区域",
    "custom": "自定义区域",
}

REGION_TYPE_COLOR = {
    "entry": [0, 255, 0],
    "office": [0, 165, 255],
    "restricted": [0, 0, 255],
    "custom": [255, 0, 0],
}

REGION_TYPE_PRIORITY = {
    "entry": 100,
    "office": 200,
    "restricted": 300,
    "custom": 50,
}

ALERT_LEVEL_TEXT = {
    "low": "低",
    "medium": "中",
    "high": "高",
}


class RegionCanvas(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(860, 520)
        self.setMouseTracking(True)
        self.base_image: QImage | None = None
        self.regions: list[dict] = []
        self.current_points: list[tuple[float, float]] = []
        self._image_rect = QRect()

    def set_image(self, image: QImage | None) -> None:
        self.base_image = image.copy() if image is not None else None
        self.update()

    def set_regions(self, regions: list[dict]) -> None:
        self.regions = [dict(region) for region in regions]
        self.update()

    def clear_current_points(self) -> None:
        self.current_points.clear()
        self.update()

    def undo_last_point(self) -> None:
        if self.current_points:
            self.current_points.pop()
            self.update()

    def take_current_points(self) -> list[list[float]]:
        points = [[round(x, 4), round(y, 4)] for x, y in self.current_points]
        self.current_points.clear()
        self.update()
        return points

    def get_current_points(self) -> list[list[float]]:
        return [[round(x, 4), round(y, 4)] for x, y in self.current_points]

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0f172a"))
        self._draw_base_image(painter)
        self._draw_regions(painter)
        self._draw_current_polygon(painter)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or self.base_image is None:
            return
        if not self._image_rect.contains(event.pos()):
            return

        point = self._widget_to_normalized(event.pos())
        if point is None:
            return
        self.current_points.append(point)
        self.update()

    def _draw_base_image(self, painter: QPainter) -> None:
        if self.base_image is None or self.base_image.isNull():
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(self.rect(), Qt.AlignCenter, "请先加载一张画面截图，再进行区域绘制")
            self._image_rect = QRect()
            return

        pixmap = QPixmap.fromImage(self.base_image)
        scaled = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self._image_rect = QRect(x, y, scaled.width(), scaled.height())
        painter.drawPixmap(self._image_rect, scaled)

    def _draw_regions(self, painter: QPainter) -> None:
        if self.base_image is None or self._image_rect.isNull():
            return

        for region in self.regions:
            color = self._to_qcolor(region.get("color", [0, 255, 0]))
            points = [self._normalized_to_widget(point) for point in region.get("points", [])]
            if len(points) < 3:
                continue
            painter.setPen(QPen(color, 2))
            painter.drawPolygon(QPolygon(points))
            painter.fillRect(points[0].x(), max(0, points[0].y() - 26), 160, 24, QColor(255, 255, 255, 220))
            painter.setPen(color)
            painter.drawText(points[0].x() + 6, max(18, points[0].y() - 8), region.get("name", "未命名区域"))

    def _draw_current_polygon(self, painter: QPainter) -> None:
        if self._image_rect.isNull() or not self.current_points:
            return

        color = QColor("#22c55e")
        painter.setPen(QPen(color, 2, Qt.DashLine))
        widget_points = [self._normalized_to_widget(point) for point in self.current_points]

        for point in widget_points:
            painter.setBrush(color)
            painter.drawEllipse(point, 4, 4)

        for start, end in zip(widget_points[:-1], widget_points[1:]):
            painter.drawLine(start, end)

        if len(widget_points) >= 3:
            painter.setPen(QPen(color, 1, Qt.DotLine))
            painter.drawLine(widget_points[-1], widget_points[0])

    def _widget_to_normalized(self, point: QPoint) -> tuple[float, float] | None:
        if self._image_rect.isNull():
            return None
        relative_x = (point.x() - self._image_rect.left()) / max(1, self._image_rect.width())
        relative_y = (point.y() - self._image_rect.top()) / max(1, self._image_rect.height())
        return max(0.0, min(1.0, relative_x)), max(0.0, min(1.0, relative_y))

    def _normalized_to_widget(self, point: list[float] | tuple[float, float]) -> QPoint:
        x = self._image_rect.left() + int(point[0] * self._image_rect.width())
        y = self._image_rect.top() + int(point[1] * self._image_rect.height())
        return QPoint(x, y)

    def _to_qcolor(self, color: list[int] | tuple[int, int, int]) -> QColor:
        blue, green, red = color
        return QColor(red, green, blue)


class RegionEditorDialog(QDialog):
    def __init__(self, config_path: str, current_image: QImage | None = None, on_saved=None, parent=None) -> None:
        super().__init__(parent)
        self.config_path = config_path
        self.on_saved = on_saved
        self.config = load_yaml_config(config_path)
        self.regions: list[dict] = [dict(region) for region in self.config.get("regions", [])]

        self.setWindowTitle("区域绘制工具")
        self.resize(1420, 860)

        self.canvas = RegionCanvas()
        self.canvas.set_image(current_image)
        self.canvas.set_regions(self.regions)

        self.region_table = QTableWidget(0, 4)
        self.region_table.setHorizontalHeaderLabels(["区域名称", "区域类型", "优先级", "最大停留(秒)"])
        self.region_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.region_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.region_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.region_table.setAlternatingRowColors(True)
        self.region_table.verticalHeader().setVisible(False)
        self.region_table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        header = self.region_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)

        self.name_edit = QLineEdit()
        self.type_combo = QComboBox()
        self.type_combo.addItem("入口区域", "entry")
        self.type_combo.addItem("办公区域", "office")
        self.type_combo.addItem("受限区域", "restricted")
        self.type_combo.addItem("自定义区域", "custom")
        self.type_combo.currentIndexChanged.connect(self._sync_form_defaults)

        self.priority_spin = QSpinBox()
        self.priority_spin.setRange(1, 999)
        self.priority_spin.setValue(100)

        self.dwell_spin = QSpinBox()
        self.dwell_spin.setRange(0, 86400)
        self.dwell_spin.setValue(30)

        self.alert_level_combo = QComboBox()
        self.alert_level_combo.addItem("低", "low")
        self.alert_level_combo.addItem("中", "medium")
        self.alert_level_combo.addItem("高", "high")

        self.tip_label = QLabel("左侧画布：单击逐点绘制多边形。至少 3 个点后，点击“完成当前区域”保存。")
        self.tip_label.setWordWrap(True)
        self.tip_label.setStyleSheet("color:#475569;")

        self._build_layout()
        self._sync_form_defaults()
        self.refresh_region_table()

    def _build_layout(self) -> None:
        form_group = QGroupBox("当前区域参数")
        form_layout = QFormLayout(form_group)
        form_layout.addRow("区域名称", self.name_edit)
        form_layout.addRow("区域类型", self.type_combo)
        form_layout.addRow("区域优先级", self.priority_spin)
        form_layout.addRow("最大停留秒数", self.dwell_spin)
        form_layout.addRow("告警等级", self.alert_level_combo)

        load_image_button = QPushButton("加载图片")
        load_image_button.clicked.connect(self.load_image)

        clear_points_button = QPushButton("重新绘制")
        clear_points_button.clicked.connect(self.canvas.clear_current_points)

        undo_point_button = QPushButton("撤销上一个点")
        undo_point_button.clicked.connect(self.canvas.undo_last_point)

        finish_region_button = QPushButton("完成当前区域")
        finish_region_button.clicked.connect(self.finish_current_region)

        delete_region_button = QPushButton("删除选中区域")
        delete_region_button.clicked.connect(self.delete_selected_region)

        save_button = QPushButton("保存区域配置")
        save_button.clicked.connect(self.save_regions)

        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.close)

        action_layout = QVBoxLayout()
        action_layout.setSpacing(10)
        action_layout.addWidget(load_image_button)
        action_layout.addWidget(clear_points_button)
        action_layout.addWidget(undo_point_button)
        action_layout.addWidget(finish_region_button)
        action_layout.addWidget(delete_region_button)
        action_layout.addWidget(save_button)
        action_layout.addStretch(1)
        action_layout.addWidget(close_button)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(12)
        right_layout.addWidget(form_group)
        right_layout.addWidget(self.tip_label)
        right_layout.addWidget(self.region_table, 1)
        right_layout.addLayout(action_layout)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([960, 420])

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(12)
        root_layout.addWidget(splitter)

    def load_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择一张用于绘制区域的截图",
            str(Path.cwd()),
            "Image Files (*.jpg *.jpeg *.png *.bmp);;All Files (*)",
        )
        if not file_path:
            return

        image = QImage(file_path)
        if image.isNull():
            QMessageBox.warning(self, "加载失败", "所选图片无法打开，请重新选择。")
            return
        self.canvas.set_image(image)

    def finish_current_region(self) -> None:
        if self.canvas.base_image is None or self.canvas.base_image.isNull():
            QMessageBox.warning(self, "无法保存", "请先加载一张截图。")
            return

        region_name = self.name_edit.text().strip()
        if not region_name:
            QMessageBox.warning(self, "信息不完整", "请先填写区域名称。")
            return

        points = self.canvas.get_current_points()
        if len(points) < 3:
            QMessageBox.warning(self, "点数不足", "一个区域至少需要 3 个点。")
            return
        self.canvas.take_current_points()

        region_type = self.type_combo.currentData()
        region = {
            "name": region_name,
            "type": region_type,
            "color": REGION_TYPE_COLOR.get(region_type, [255, 0, 0]),
            "priority": self.priority_spin.value(),
            "max_dwell_seconds": self.dwell_spin.value(),
            "alert_level": self.alert_level_combo.currentData(),
            "points": points,
        }
        self.regions.append(region)
        self.canvas.set_regions(self.regions)
        self.refresh_region_table()

    def delete_selected_region(self) -> None:
        row = self.region_table.currentRow()
        if row < 0 or row >= len(self.regions):
            QMessageBox.information(self, "提示", "请先在右侧列表中选择一个区域。")
            return

        region_name = self.regions[row].get("name", "未命名区域")
        confirm = QMessageBox.question(self, "确认删除", f"确定删除区域“{region_name}”吗？")
        if confirm != QMessageBox.Yes:
            return

        self.regions.pop(row)
        self.canvas.set_regions(self.regions)
        self.refresh_region_table()

    def save_regions(self) -> None:
        self.config["regions"] = self.regions
        save_yaml_config(self.config_path, self.config)
        if callable(self.on_saved):
            self.on_saved()
        QMessageBox.information(self, "保存成功", "区域配置已保存并重新加载。")

    def refresh_region_table(self) -> None:
        self.region_table.setRowCount(len(self.regions))
        for row, region in enumerate(self.regions):
            values = [
                region.get("name", ""),
                REGION_TYPE_TEXT.get(region.get("type", "custom"), region.get("type", "")),
                str(region.get("priority", "")),
                str(region.get("max_dwell_seconds", "")),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(value)
                self.region_table.setItem(row, column, item)

    def _sync_form_defaults(self) -> None:
        region_type = self.type_combo.currentData()
        self.priority_spin.setValue(REGION_TYPE_PRIORITY.get(region_type, 50))
        if region_type == "entry":
            self.dwell_spin.setValue(20)
            self.alert_level_combo.setCurrentIndex(0)
            if not self.name_edit.text().strip():
                self.name_edit.setText("入口区域")
        elif region_type == "office":
            self.dwell_spin.setValue(1800)
            self.alert_level_combo.setCurrentIndex(1)
            if not self.name_edit.text().strip():
                self.name_edit.setText("办公区域")
        elif region_type == "restricted":
            self.dwell_spin.setValue(30)
            self.alert_level_combo.setCurrentIndex(2)
            if not self.name_edit.text().strip():
                self.name_edit.setText("受限区域")
        else:
            self.dwell_spin.setValue(60)
            self.alert_level_combo.setCurrentIndex(1)
