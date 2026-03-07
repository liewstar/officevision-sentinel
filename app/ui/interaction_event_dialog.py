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


EVENT_TYPE_LABELS = {
    "co_presence": "同区域共现",
    "close_contact": "近距离接触",
}


class InteractionEventDialog(QDialog):
    def __init__(self, fetch_events, parent=None) -> None:
        super().__init__(parent)
        self.fetch_events = fetch_events
        self.setWindowTitle("人员交集记录")
        self.resize(1080, 600)

        self.tip_label = QLabel("展示最近 200 条人员交集/共现事件")

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            "时间",
            "事件类型",
            "人员A",
            "人员B",
            "区域",
            "持续时长(秒)",
            "距离(px)",
        ])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Stretch)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeToContents)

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
                event.get("person_name_a", "未知人员"),
                event.get("person_name_b", "未知人员"),
                event.get("region_name", "") or "-",
                str(event.get("duration_seconds", 0)),
                str(event.get("distance_px", 0)),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(str(value))
                self.table.setItem(row, column, item)
