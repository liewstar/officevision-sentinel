from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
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


class RegionCanvas(QWidget):
    region_selected = pyqtSignal(int)
    region_created = pyqtSignal(object)
    region_geometry_changed = pyqtSignal(int, object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(900, 560)
        self.setMouseTracking(True)

        self.base_image: QImage | None = None
        self.regions: list[dict] = []
        self.selected_index: int = -1

        self._image_rect = QRect()
        self._mode = "idle"
        self._create_start: tuple[float, float] | None = None
        self._preview_rect: tuple[float, float, float, float] | None = None
        self._drag_start: tuple[float, float] | None = None
        self._initial_rect: tuple[float, float, float, float] | None = None
        self._working_rect: tuple[float, float, float, float] | None = None
        self._active_handle: str | None = None

    def set_image(self, image: QImage | None) -> None:
        self.base_image = image.copy() if image is not None else None
        self.update()

    def set_regions(self, regions: list[dict]) -> None:
        self.regions = [dict(region) for region in regions]
        if self.selected_index >= len(self.regions):
            self.selected_index = -1
        self._working_rect = None
        self.update()

    def set_selected_index(self, index: int) -> None:
        self.selected_index = index if 0 <= index < len(self.regions) else -1
        self._working_rect = None
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0f172a"))
        self._draw_base_image(painter)
        self._draw_regions(painter)
        self._draw_preview_rect(painter)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or self.base_image is None or self.base_image.isNull():
            return
        if not self._image_rect.contains(event.pos()):
            return

        point = self._widget_to_normalized(event.pos())
        if point is None:
            return

        handle = self._hit_test_handle(event.pos())
        if handle is not None and self.selected_index >= 0:
            self._mode = "resize"
            self._active_handle = handle
            self._drag_start = point
            self._initial_rect = self._region_to_rect(self.regions[self.selected_index])
            self._working_rect = self._initial_rect
            return

        hit_index = self._find_region_at_point(point)
        if hit_index >= 0:
            self.selected_index = hit_index
            self.region_selected.emit(hit_index)
            self._mode = "move"
            self._drag_start = point
            self._initial_rect = self._region_to_rect(self.regions[hit_index])
            self._working_rect = self._initial_rect
            self.update()
            return

        self.selected_index = -1
        self.region_selected.emit(-1)
        self._mode = "create"
        self._create_start = point
        self._preview_rect = (point[0], point[1], point[0], point[1])
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._image_rect.isNull():
            return
        point = self._widget_to_normalized(event.pos())
        if point is None:
            return

        if self._mode == "create" and self._create_start is not None:
            self._preview_rect = self._normalize_rect(self._create_start, point)
            self.update()
            return

        if self._mode == "move" and self._drag_start is not None and self._initial_rect is not None:
            dx = point[0] - self._drag_start[0]
            dy = point[1] - self._drag_start[1]
            self._working_rect = self._translate_rect(self._initial_rect, dx, dy)
            self.update()
            return

        if self._mode == "resize" and self._initial_rect is not None and self._active_handle is not None:
            self._working_rect = self._resize_rect(self._initial_rect, point, self._active_handle)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._mode == "create" and self._preview_rect is not None:
            if self._rect_area(self._preview_rect) >= 0.0015:
                self.region_created.emit(self._rect_to_points(self._preview_rect))
            self._preview_rect = None

        elif self._mode in {"move", "resize"} and self.selected_index >= 0 and self._working_rect is not None:
            self.region_geometry_changed.emit(self.selected_index, self._rect_to_points(self._working_rect))

        self._mode = "idle"
        self._create_start = None
        self._drag_start = None
        self._initial_rect = None
        self._working_rect = None
        self._active_handle = None
        self.update()

    def _draw_base_image(self, painter: QPainter) -> None:
        if self.base_image is None or self.base_image.isNull():
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(self.rect(), Qt.AlignCenter, "当前没有可用画面，请先从主界面打开视频，或在右侧加载一张截图。")
            self._image_rect = QRect()
            return

        pixmap = QPixmap.fromImage(self.base_image)
        scaled = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        left = (self.width() - scaled.width()) // 2
        top = (self.height() - scaled.height()) // 2
        self._image_rect = QRect(left, top, scaled.width(), scaled.height())
        painter.drawPixmap(self._image_rect, scaled)

    def _draw_regions(self, painter: QPainter) -> None:
        if self._image_rect.isNull():
            return

        for index, region in enumerate(self.regions):
            painter.save()
            rect = self._working_rect if index == self.selected_index and self._working_rect is not None else self._region_to_rect(region)
            widget_rect = self._normalized_rect_to_widget_rect(rect)
            color = self._to_qcolor(region.get("color", [0, 255, 0]))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(color, 2 if index != self.selected_index else 3))
            painter.drawRect(widget_rect)

            label_rect = QRect(widget_rect.left(), max(0, widget_rect.top() - 28), 190, 24)
            painter.fillRect(label_rect, QColor(255, 255, 255, 225))
            painter.setPen(color)
            painter.drawText(label_rect.adjusted(6, 0, -6, 0), Qt.AlignVCenter | Qt.AlignLeft, region.get("name", "未命名区域"))

            if index == self.selected_index:
                self._draw_handles(painter, widget_rect, color)
            painter.restore()

    def _draw_preview_rect(self, painter: QPainter) -> None:
        if self._preview_rect is None:
            return

        painter.save()
        widget_rect = self._normalized_rect_to_widget_rect(self._preview_rect)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#22c55e"), 2, Qt.DashLine))
        painter.drawRect(widget_rect)
        painter.fillRect(QRect(widget_rect.left(), max(0, widget_rect.top() - 28), 180, 24), QColor(255, 255, 255, 225))
        painter.setPen(QColor("#15803d"))
        painter.drawText(widget_rect.left() + 6, max(18, widget_rect.top() - 10), "拖拽中：松开即新建区域")
        painter.restore()

    def _draw_handles(self, painter: QPainter, widget_rect: QRect, color: QColor) -> None:
        painter.save()
        painter.setBrush(QColor(255, 255, 255))
        painter.setPen(QPen(color, 2))
        for point in self._handle_points(widget_rect).values():
            painter.drawRect(point.x() - 5, point.y() - 5, 10, 10)
        painter.restore()

    def _find_region_at_point(self, point: tuple[float, float]) -> int:
        for index in range(len(self.regions) - 1, -1, -1):
            rect = self._region_to_rect(self.regions[index])
            if rect[0] <= point[0] <= rect[2] and rect[1] <= point[1] <= rect[3]:
                return index
        return -1

    def _hit_test_handle(self, widget_point: QPoint) -> str | None:
        if self.selected_index < 0:
            return None
        rect = self._working_rect if self._working_rect is not None else self._region_to_rect(self.regions[self.selected_index])
        widget_rect = self._normalized_rect_to_widget_rect(rect)
        for name, point in self._handle_points(widget_rect).items():
            hit_box = QRect(point.x() - 8, point.y() - 8, 16, 16)
            if hit_box.contains(widget_point):
                return name
        return None

    def _handle_points(self, rect: QRect) -> dict[str, QPoint]:
        return {
            "tl": QPoint(rect.left(), rect.top()),
            "tr": QPoint(rect.right(), rect.top()),
            "br": QPoint(rect.right(), rect.bottom()),
            "bl": QPoint(rect.left(), rect.bottom()),
        }

    def _region_to_rect(self, region: dict) -> tuple[float, float, float, float]:
        points = region.get("points", [])
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        return min(xs), min(ys), max(xs), max(ys)

    def _rect_to_points(self, rect: tuple[float, float, float, float]) -> list[list[float]]:
        left, top, right, bottom = rect
        return [
            [round(left, 4), round(top, 4)],
            [round(right, 4), round(top, 4)],
            [round(right, 4), round(bottom, 4)],
            [round(left, 4), round(bottom, 4)],
        ]

    def _normalized_rect_to_widget_rect(self, rect: tuple[float, float, float, float]) -> QRect:
        left, top, right, bottom = rect
        x1 = self._image_rect.left() + int(left * self._image_rect.width())
        y1 = self._image_rect.top() + int(top * self._image_rect.height())
        x2 = self._image_rect.left() + int(right * self._image_rect.width())
        y2 = self._image_rect.top() + int(bottom * self._image_rect.height())
        return QRect(QPoint(x1, y1), QPoint(x2, y2)).normalized()

    def _widget_to_normalized(self, point: QPoint) -> tuple[float, float] | None:
        if self._image_rect.isNull() or not self._image_rect.contains(point):
            return None
        x = (point.x() - self._image_rect.left()) / max(1, self._image_rect.width())
        y = (point.y() - self._image_rect.top()) / max(1, self._image_rect.height())
        return max(0.0, min(1.0, x)), max(0.0, min(1.0, y))

    def _normalize_rect(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> tuple[float, float, float, float]:
        left = min(start[0], end[0])
        top = min(start[1], end[1])
        right = max(start[0], end[0])
        bottom = max(start[1], end[1])
        return self._clamp_rect((left, top, right, bottom))

    def _translate_rect(
        self,
        rect: tuple[float, float, float, float],
        dx: float,
        dy: float,
    ) -> tuple[float, float, float, float]:
        left, top, right, bottom = rect
        width = right - left
        height = bottom - top
        new_left = min(max(0.0, left + dx), 1.0 - width)
        new_top = min(max(0.0, top + dy), 1.0 - height)
        return new_left, new_top, new_left + width, new_top + height

    def _resize_rect(
        self,
        rect: tuple[float, float, float, float],
        point: tuple[float, float],
        handle: str,
    ) -> tuple[float, float, float, float]:
        left, top, right, bottom = rect
        min_size = 0.02

        if handle == "tl":
            left = min(point[0], right - min_size)
            top = min(point[1], bottom - min_size)
        elif handle == "tr":
            right = max(point[0], left + min_size)
            top = min(point[1], bottom - min_size)
        elif handle == "br":
            right = max(point[0], left + min_size)
            bottom = max(point[1], top + min_size)
        elif handle == "bl":
            left = min(point[0], right - min_size)
            bottom = max(point[1], top + min_size)

        return self._clamp_rect((left, top, right, bottom), min_size=min_size)

    def _clamp_rect(
        self,
        rect: tuple[float, float, float, float],
        min_size: float = 0.01,
    ) -> tuple[float, float, float, float]:
        left, top, right, bottom = rect
        left = max(0.0, min(1.0, left))
        top = max(0.0, min(1.0, top))
        right = max(left + min_size, min(1.0, right))
        bottom = max(top + min_size, min(1.0, bottom))
        if right > 1.0:
            right = 1.0
            left = max(0.0, right - min_size)
        if bottom > 1.0:
            bottom = 1.0
            top = max(0.0, bottom - min_size)
        return left, top, right, bottom

    def _rect_area(self, rect: tuple[float, float, float, float]) -> float:
        return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])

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
        self._loading_form = False

        self.setWindowTitle("区域绘制工具")
        self.resize(1460, 880)
        self.setStyleSheet(
            """
            QWidget {
                font-family: Microsoft YaHei, Segoe UI, sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                background: #ffffff;
                border: 1px solid #dbe4f0;
                border-radius: 12px;
                margin-top: 10px;
                font-weight: 600;
            }
            QGroupBox::title {
                left: 12px;
                padding: 0 6px;
            }
            QPushButton {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 10px;
                padding: 8px 14px;
            }
            QPushButton:hover {
                background: #eff6ff;
                border-color: #93c5fd;
            }
            QTableWidget {
                border: none;
                background: #ffffff;
                alternate-background-color: #f8fbff;
            }
            QHeaderView::section {
                background: #f8fafc;
                padding: 8px;
                border: none;
                border-bottom: 1px solid #e2e8f0;
                font-weight: 600;
            }
            QLabel#tipLabel {
                color: #475569;
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 10px 12px;
            }
            """
        )

        self.canvas = RegionCanvas()
        self.canvas.set_image(current_image)
        self.canvas.set_regions(self.regions)
        self.canvas.region_selected.connect(self.on_canvas_region_selected)
        self.canvas.region_created.connect(self.add_region_from_points)
        self.canvas.region_geometry_changed.connect(self.update_region_geometry)

        self.region_table = QTableWidget(0, 4)
        self.region_table.setHorizontalHeaderLabels(["区域名称", "区域类型", "优先级", "停留秒数"])
        self.region_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.region_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.region_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.region_table.setAlternatingRowColors(True)
        self.region_table.verticalHeader().setVisible(False)
        self.region_table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.region_table.itemSelectionChanged.connect(self.on_region_table_selection_changed)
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
        self.type_combo.currentIndexChanged.connect(self.on_type_changed)

        self.priority_spin = QSpinBox()
        self.priority_spin.setRange(1, 999)

        self.dwell_spin = QSpinBox()
        self.dwell_spin.setRange(0, 86400)

        self.alert_level_combo = QComboBox()
        self.alert_level_combo.addItem("低", "low")
        self.alert_level_combo.addItem("中", "medium")
        self.alert_level_combo.addItem("高", "high")

        self.allowed_roles_edit = QLineEdit()
        self.allowed_roles_edit.setPlaceholderText("employee, visitor")

        self.require_employee_companion_check = QCheckBox("访客需员工陪同")

        self.tip_label = QLabel(
            "操作更简单了：在空白处直接拖拽即可新建矩形区域；点击已有区域后可直接拖动位置；拖动四角小方块可缩放。"
        )
        self.tip_label.setObjectName("tipLabel")
        self.tip_label.setWordWrap(True)

        self._build_layout()
        self.apply_defaults_for_type(self.type_combo.currentData())
        self.refresh_region_table()

    def _build_layout(self) -> None:
        basic_group = QGroupBox("基础信息")
        basic_form = QFormLayout(basic_group)
        basic_form.addRow("区域名称", self.name_edit)
        basic_form.addRow("区域类型", self.type_combo)

        advanced_group = QGroupBox("高级设置")
        advanced_form = QFormLayout(advanced_group)
        advanced_form.addRow("优先级", self.priority_spin)
        advanced_form.addRow("最大停留秒数", self.dwell_spin)
        advanced_form.addRow("告警等级", self.alert_level_combo)
        advanced_form.addRow("允许角色", self.allowed_roles_edit)
        advanced_form.addRow("陪同要求", self.require_employee_companion_check)

        load_image_button = QPushButton("从文件加载截图")
        load_image_button.clicked.connect(self.load_image)

        update_region_button = QPushButton("更新选中区域")
        update_region_button.clicked.connect(self.update_selected_region_info)

        clear_selection_button = QPushButton("取消当前选择")
        clear_selection_button.clicked.connect(self.clear_selection)

        delete_region_button = QPushButton("删除选中区域")
        delete_region_button.clicked.connect(self.delete_selected_region)

        save_button = QPushButton("保存区域配置")
        save_button.clicked.connect(self.save_regions)

        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.close)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(12)
        right_layout.addWidget(self.tip_label)
        right_layout.addWidget(basic_group)
        right_layout.addWidget(advanced_group)
        right_layout.addWidget(self.region_table, 1)
        right_layout.addWidget(load_image_button)
        right_layout.addWidget(update_region_button)
        right_layout.addWidget(clear_selection_button)
        right_layout.addWidget(delete_region_button)
        right_layout.addWidget(save_button)
        right_layout.addStretch(1)
        right_layout.addWidget(close_button)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([1020, 400])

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

    def add_region_from_points(self, points: list[list[float]]) -> None:
        region_type = self.type_combo.currentData()
        region_name = self.name_edit.text().strip() or self._build_default_region_name(region_type)
        region = {
            "name": region_name,
            "type": region_type,
            "color": REGION_TYPE_COLOR.get(region_type, [255, 0, 0]),
            "priority": self.priority_spin.value(),
            "max_dwell_seconds": self.dwell_spin.value(),
            "alert_level": self.alert_level_combo.currentData(),
            "allowed_roles": self._parse_allowed_roles_text(),
            "require_employee_companion": self.require_employee_companion_check.isChecked(),
            "points": points,
        }
        self.regions.append(region)
        self.canvas.set_regions(self.regions)
        self.refresh_region_table()
        self.select_region(len(self.regions) - 1)

    def update_region_geometry(self, index: int, points: list[list[float]]) -> None:
        if 0 <= index < len(self.regions):
            self.regions[index]["points"] = points
            self.canvas.set_regions(self.regions)
            self.canvas.set_selected_index(index)
            self.refresh_region_table()
            self.select_region(index)

    def update_selected_region_info(self) -> None:
        index = self.region_table.currentRow()
        if index < 0 or index >= len(self.regions):
            QMessageBox.information(self, "提示", "请先选择一个区域。")
            return

        region_type = self.type_combo.currentData()
        region_name = self.name_edit.text().strip() or self._build_default_region_name(region_type)
        region = self.regions[index]
        region["name"] = region_name
        region["type"] = region_type
        region["color"] = REGION_TYPE_COLOR.get(region_type, [255, 0, 0])
        region["priority"] = self.priority_spin.value()
        region["max_dwell_seconds"] = self.dwell_spin.value()
        region["alert_level"] = self.alert_level_combo.currentData()
        region["allowed_roles"] = self._parse_allowed_roles_text()
        region["require_employee_companion"] = self.require_employee_companion_check.isChecked()

        self.canvas.set_regions(self.regions)
        self.canvas.set_selected_index(index)
        self.refresh_region_table()
        self.select_region(index)
        QMessageBox.information(self, "更新成功", "选中区域的名称和属性已更新。")

    def delete_selected_region(self) -> None:
        index = self.region_table.currentRow()
        if index < 0 or index >= len(self.regions):
            QMessageBox.information(self, "提示", "请先选择一个区域。")
            return

        region_name = self.regions[index].get("name", "未命名区域")
        confirm = QMessageBox.question(self, "确认删除", f"确定删除区域“{region_name}”吗？")
        if confirm != QMessageBox.Yes:
            return

        self.regions.pop(index)
        self.canvas.set_regions(self.regions)
        self.refresh_region_table()
        self.clear_selection()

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

    def on_region_table_selection_changed(self) -> None:
        if self._loading_form:
            return
        index = self.region_table.currentRow()
        self.canvas.set_selected_index(index)
        self.populate_form(index)

    def on_canvas_region_selected(self, index: int) -> None:
        self.select_region(index)

    def select_region(self, index: int) -> None:
        self._loading_form = True
        if 0 <= index < len(self.regions):
            self.region_table.selectRow(index)
            self.canvas.set_selected_index(index)
            self.populate_form(index)
        else:
            self.region_table.clearSelection()
            self.canvas.set_selected_index(-1)
            self.populate_form(-1)
        self._loading_form = False

    def clear_selection(self) -> None:
        self._loading_form = True
        self.region_table.clearSelection()
        self.canvas.set_selected_index(-1)
        self.name_edit.clear()
        self.apply_defaults_for_type(self.type_combo.currentData())
        self._loading_form = False

    def populate_form(self, index: int) -> None:
        self._loading_form = True
        if 0 <= index < len(self.regions):
            region = self.regions[index]
            self.name_edit.setText(region.get("name", ""))
            type_index = max(0, self.type_combo.findData(region.get("type", "custom")))
            self.type_combo.setCurrentIndex(type_index)
            self.priority_spin.setValue(int(region.get("priority", 50)))
            self.dwell_spin.setValue(int(region.get("max_dwell_seconds", 0)))
            alert_index = max(0, self.alert_level_combo.findData(region.get("alert_level", "medium")))
            self.alert_level_combo.setCurrentIndex(alert_index)
            self.allowed_roles_edit.setText(self._format_allowed_roles(region.get("allowed_roles", [])))
            self.require_employee_companion_check.setChecked(bool(region.get("require_employee_companion", False)))
        else:
            self.name_edit.clear()
            self.apply_defaults_for_type(self.type_combo.currentData())
        self._loading_form = False

    def on_type_changed(self) -> None:
        if self._loading_form:
            return
        self.apply_defaults_for_type(self.type_combo.currentData())

    def apply_defaults_for_type(self, region_type: str) -> None:
        self.priority_spin.setValue(REGION_TYPE_PRIORITY.get(region_type, 50))
        if region_type == "entry":
            self.dwell_spin.setValue(20)
            self.alert_level_combo.setCurrentIndex(0)
            self.allowed_roles_edit.setText("")
            self.require_employee_companion_check.setChecked(False)
        elif region_type == "office":
            self.dwell_spin.setValue(1800)
            self.alert_level_combo.setCurrentIndex(1)
            self.allowed_roles_edit.setText("employee, visitor")
            self.require_employee_companion_check.setChecked(False)
        elif region_type == "restricted":
            self.dwell_spin.setValue(30)
            self.alert_level_combo.setCurrentIndex(2)
            self.allowed_roles_edit.setText("employee")
            self.require_employee_companion_check.setChecked(False)
        else:
            self.dwell_spin.setValue(60)
            self.alert_level_combo.setCurrentIndex(1)
            self.allowed_roles_edit.setText("employee, visitor")
            self.require_employee_companion_check.setChecked(False)

        if not self.name_edit.text().strip():
            self.name_edit.setText(self._build_default_region_name(region_type))

    def _parse_allowed_roles_text(self) -> list[str]:
        text = self.allowed_roles_edit.text().strip()
        if not text:
            return []
        return [item.strip() for item in text.split(",") if item.strip()]

    def _format_allowed_roles(self, allowed_roles: list[str]) -> str:
        return ", ".join(role.strip() for role in allowed_roles if role.strip())

    def _build_default_region_name(self, region_type: str) -> str:
        base_name = REGION_TYPE_TEXT.get(region_type, "自定义区域")
        existing_names = {region.get("name", "") for region in self.regions}
        if base_name not in existing_names:
            return base_name
        index = 2
        while f"{base_name}{index}" in existing_names:
            index += 1
        return f"{base_name}{index}"
