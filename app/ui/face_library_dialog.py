from __future__ import annotations

import shutil
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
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
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import load_people_config, save_people_config


PERSON_TYPE_LABELS = {
    "employee": "内部员工",
    "visitor": "访客",
    "unknown": "未知人员",
}


class PersonEditorDialog(QDialog):
    def __init__(self, person: dict | None = None, parent=None) -> None:
        super().__init__(parent)
        self.person = person or {}
        self.setWindowTitle("人员信息")
        self.resize(420, 220)

        self.person_code_edit = QLineEdit(self.person.get("person_code", ""))
        self.name_edit = QLineEdit(self.person.get("name", ""))
        self.department_edit = QLineEdit(self.person.get("department", ""))
        self.position_edit = QLineEdit(self.person.get("position", ""))
        self.person_type_combo = QComboBox()
        self.person_type_combo.addItem("内部员工", "employee")
        self.person_type_combo.addItem("访客", "visitor")
        self.person_type_combo.addItem("未知人员", "unknown")

        current_type = self.person.get("person_type", "employee")
        index = max(0, self.person_type_combo.findData(current_type))
        self.person_type_combo.setCurrentIndex(index)

        if self.person.get("person_code"):
            self.person_code_edit.setReadOnly(True)

        form_layout = QFormLayout()
        form_layout.addRow("人员编号", self.person_code_edit)
        form_layout.addRow("姓名", self.name_edit)
        form_layout.addRow("人员类型", self.person_type_combo)
        form_layout.addRow("部门", self.department_edit)
        form_layout.addRow("岗位", self.position_edit)

        confirm_button = QPushButton("确认")
        confirm_button.clicked.connect(self.accept)
        cancel_button = QPushButton("取消")
        cancel_button.clicked.connect(self.reject)

        button_layout = QHBoxLayout()
        button_layout.addStretch(1)
        button_layout.addWidget(confirm_button)
        button_layout.addWidget(cancel_button)

        root_layout = QVBoxLayout(self)
        root_layout.addLayout(form_layout)
        root_layout.addStretch(1)
        root_layout.addLayout(button_layout)

    def get_person_data(self) -> dict:
        return {
            "person_code": self.person_code_edit.text().strip(),
            "name": self.name_edit.text().strip(),
            "person_type": self.person_type_combo.currentData(),
            "department": self.department_edit.text().strip(),
            "position": self.position_edit.text().strip(),
            "remark": self.person.get("remark", ""),
            "face_images": list(self.person.get("face_images", [])),
        }

    def accept(self) -> None:
        person_code = self.person_code_edit.text().strip()
        name = self.name_edit.text().strip()
        if not person_code:
            QMessageBox.warning(self, "信息不完整", "请填写人员编号。")
            return
        if not name:
            QMessageBox.warning(self, "信息不完整", "请填写姓名。")
            return
        super().accept()


class FaceLibraryDialog(QDialog):
    def __init__(self, people_config_path: str, on_saved=None, parent=None) -> None:
        super().__init__(parent)
        self.people_config_path = Path(people_config_path)
        self.on_saved = on_saved
        self.people: list[dict] = load_people_config(self.people_config_path)

        self.setWindowTitle("人脸库管理")
        self.resize(1100, 680)

        self.people_table = QTableWidget(0, 4)
        self.people_table.setHorizontalHeaderLabels(["编号", "姓名", "类型", "样本数"])
        self.people_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.people_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.people_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.people_table.setAlternatingRowColors(True)
        self.people_table.verticalHeader().setVisible(False)
        people_header = self.people_table.horizontalHeader()
        people_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        people_header.setSectionResizeMode(1, QHeaderView.Stretch)
        people_header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        people_header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.people_table.itemSelectionChanged.connect(self.refresh_face_list)

        self.face_list = QListWidget()
        self.face_list.itemSelectionChanged.connect(self.update_preview)

        self.preview_label = QLabel("选择右侧样本后可预览")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(220)
        self.preview_label.setStyleSheet(
            "background:#f8fafc;border:1px dashed #cbd5e1;border-radius:10px;color:#64748b;"
        )

        self.path_hint_label = QLabel("当前还没有样本图片")
        self.path_hint_label.setWordWrap(True)
        self.path_hint_label.setStyleSheet("color:#64748b;")

        self._build_layout()
        self.refresh_people_table()

    def _build_layout(self) -> None:
        tip_label = QLabel("可在这里新增人员、上传人脸样本、删除样本，并保存到本地配置文件。")
        tip_label.setStyleSheet("color:#475569;")

        left_group = QGroupBox("人员列表")
        left_layout = QVBoxLayout(left_group)
        left_layout.addWidget(self.people_table)

        right_group = QGroupBox("样本图片")
        right_layout = QVBoxLayout(right_group)
        right_layout.addWidget(self.face_list)
        right_layout.addWidget(self.preview_label)
        right_layout.addWidget(self.path_hint_label)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_group)
        splitter.addWidget(right_group)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([620, 420])

        add_person_button = QPushButton("新增人员")
        add_person_button.clicked.connect(self.add_person)

        edit_person_button = QPushButton("编辑人员")
        edit_person_button.clicked.connect(self.edit_person)

        remove_person_button = QPushButton("删除人员")
        remove_person_button.clicked.connect(self.remove_person)

        upload_face_button = QPushButton("上传样本")
        upload_face_button.clicked.connect(self.upload_face_images)

        remove_face_button = QPushButton("删除样本")
        remove_face_button.clicked.connect(self.remove_selected_face)

        save_button = QPushButton("保存并重载")
        save_button.clicked.connect(self.save_changes)

        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.close)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)
        button_layout.addWidget(add_person_button)
        button_layout.addWidget(edit_person_button)
        button_layout.addWidget(remove_person_button)
        button_layout.addWidget(upload_face_button)
        button_layout.addWidget(remove_face_button)
        button_layout.addStretch(1)
        button_layout.addWidget(save_button)
        button_layout.addWidget(close_button)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(12)
        root_layout.addWidget(tip_label)
        root_layout.addWidget(splitter)
        root_layout.addLayout(button_layout)

    def refresh_people_table(self) -> None:
        self.people_table.setRowCount(len(self.people))
        for row, person in enumerate(self.people):
            values = [
                person.get("person_code", ""),
                person.get("name", ""),
                PERSON_TYPE_LABELS.get(person.get("person_type", "unknown"), person.get("person_type", "")),
                str(len(person.get("face_images", []))),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.people_table.setItem(row, column, item)

        if self.people and self.people_table.currentRow() < 0:
            self.people_table.selectRow(0)
        else:
            self.refresh_face_list()

    def refresh_face_list(self) -> None:
        self.face_list.clear()
        person = self.get_selected_person()
        if person is None:
            self.preview_label.setText("请选择左侧人员")
            self.path_hint_label.setText("当前未选择人员")
            return

        face_images = person.get("face_images", [])
        if not face_images:
            self.preview_label.setText("当前人员还没有样本图片")
            self.path_hint_label.setText("可以点击“上传样本”为当前人员添加人脸照片")
            return

        for image_path in face_images:
            item = QListWidgetItem(Path(image_path).name)
            item.setData(Qt.UserRole, image_path)
            item.setToolTip(image_path)
            self.face_list.addItem(item)
        self.face_list.setCurrentRow(0)

    def update_preview(self) -> None:
        current_item = self.face_list.currentItem()
        if current_item is None:
            return

        image_path = Path(current_item.data(Qt.UserRole))
        self.path_hint_label.setText(str(image_path))
        if not image_path.exists():
            self.preview_label.setText("图片文件不存在")
            return

        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            self.preview_label.setText("图片无法预览")
            return

        scaled = pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.update_preview()

    def add_person(self) -> None:
        dialog = PersonEditorDialog(parent=self)
        if dialog.exec_() != QDialog.Accepted:
            return

        person = dialog.get_person_data()
        if any(item.get("person_code") == person["person_code"] for item in self.people):
            QMessageBox.warning(self, "新增失败", "人员编号已存在，请使用新的编号。")
            return

        self.people.append(person)
        self.refresh_people_table()
        self.select_person_by_code(person["person_code"])

    def edit_person(self) -> None:
        row = self.people_table.currentRow()
        person = self.get_selected_person()
        if person is None:
            QMessageBox.information(self, "提示", "请先选择要编辑的人员。")
            return

        dialog = PersonEditorDialog(person=person, parent=self)
        if dialog.exec_() != QDialog.Accepted:
            return

        self.people[row] = dialog.get_person_data()
        self.refresh_people_table()
        self.people_table.selectRow(row)

    def remove_person(self) -> None:
        row = self.people_table.currentRow()
        person = self.get_selected_person()
        if person is None:
            QMessageBox.information(self, "提示", "请先选择要删除的人员。")
            return

        confirm = QMessageBox.question(
            self,
            "确认删除",
            f"确定删除人员“{person.get('name', '')}”及其样本记录吗？",
        )
        if confirm != QMessageBox.Yes:
            return

        for image_path in person.get("face_images", []):
            path = Path(image_path)
            if path.exists():
                path.unlink(missing_ok=True)

        folder = Path("data/faces") / person.get("person_code", "")
        if folder.exists() and folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)

        self.people.pop(row)
        self.refresh_people_table()

    def upload_face_images(self) -> None:
        person = self.get_selected_person()
        if person is None:
            QMessageBox.information(self, "提示", "请先选择一个人员后再上传样本。")
            return

        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择人脸图片",
            str(Path.cwd()),
            "Image Files (*.jpg *.jpeg *.png *.bmp);;All Files (*)",
        )
        if not file_paths:
            return

        target_dir = Path("data/faces") / person["person_code"]
        target_dir.mkdir(parents=True, exist_ok=True)
        face_images = list(person.get("face_images", []))

        for source in file_paths:
            source_path = Path(source)
            target_path = self._build_unique_target_path(target_dir, source_path.name)
            shutil.copy2(source_path, target_path)
            relative_path = target_path.as_posix()
            if relative_path not in face_images:
                face_images.append(relative_path)

        person["face_images"] = face_images
        self.refresh_people_table()
        self.select_person_by_code(person["person_code"])

    def remove_selected_face(self) -> None:
        person = self.get_selected_person()
        current_item = self.face_list.currentItem()
        if person is None or current_item is None:
            QMessageBox.information(self, "提示", "请先选择要删除的样本图片。")
            return

        image_path = current_item.data(Qt.UserRole)
        confirm = QMessageBox.question(
            self,
            "确认删除",
            f"确定删除样本图片“{Path(image_path).name}”吗？",
        )
        if confirm != QMessageBox.Yes:
            return

        person["face_images"] = [path for path in person.get("face_images", []) if path != image_path]
        file_path = Path(image_path)
        if file_path.exists():
            file_path.unlink(missing_ok=True)

        self.refresh_people_table()
        self.select_person_by_code(person["person_code"])

    def save_changes(self) -> None:
        save_people_config(self.people_config_path, self.people)
        if callable(self.on_saved):
            self.on_saved()
        QMessageBox.information(self, "保存成功", "人脸库配置已保存并重新加载。")

    def get_selected_person(self) -> dict | None:
        row = self.people_table.currentRow()
        if row < 0 or row >= len(self.people):
            return None
        return self.people[row]

    def select_person_by_code(self, person_code: str) -> None:
        for row, person in enumerate(self.people):
            if person.get("person_code") == person_code:
                self.people_table.selectRow(row)
                return

    def _build_unique_target_path(self, target_dir: Path, file_name: str) -> Path:
        candidate = target_dir / file_name
        if not candidate.exists():
            return candidate

        stem = candidate.stem
        suffix = candidate.suffix
        index = 1
        while True:
            new_candidate = target_dir / f"{stem}_{index}{suffix}"
            if not new_candidate.exists():
                return new_candidate
            index += 1

