from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


PERSON_TYPE_LABELS = {
    "employee": "内部员工",
    "visitor": "访客",
    "unknown": "未知人员",
}

EVENT_TYPE_LABELS = {
    "enter": "进入办公区",
    "exit": "离开办公区",
}


class AccessEventDialog(QDialog):
    def __init__(self, fetch_events, parent=None) -> None:
        super().__init__(parent)
        self.fetch_events = fetch_events
        self.setWindowTitle("出入记录")
        self.resize(980, 560)

        self.tip_label = QLabel("展示最近 200 条进出办公区事件")

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            "时间",
            "事件类型",
            "姓名",
            "人员类型",
            "触发区域",
            "来源区域",
            "目标区域",
        ])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.Stretch)
        header.setSectionResizeMode(5, QHeaderView.Stretch)
        header.setSectionResizeMode(6, QHeaderView.Stretch)

        self.refresh_button = QPushButton("刷新记录")
        self.refresh_button.clicked.connect(self.load_events)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tip_label)
        layout.addWidget(self.refresh_button, alignment=Qt.AlignRight)
        layout.addWidget(self.table)

        self.load_events()

    def load_events(self) -> None:
        events = self.fetch_events()
        self.table.setRowCount(len(events))
        for row, event in enumerate(events):
            values = [
                event.get("created_at", ""),
                EVENT_TYPE_LABELS.get(event.get("event_type", ""), event.get("event_type", "")),
                event.get("person_name", "未知人员"),
                PERSON_TYPE_LABELS.get(event.get("person_type", "unknown"), event.get("person_type", "unknown")),
                event.get("region_name", "") or "-",
                event.get("from_region", "") or "-",
                event.get("to_region", "") or "-",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(str(value))
                self.table.setItem(row, column, item)
