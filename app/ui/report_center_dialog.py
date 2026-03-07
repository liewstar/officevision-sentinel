from __future__ import annotations

import csv

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QFileDialog,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)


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


class ReportCenterDialog(QDialog):
    def __init__(self, pipeline, parent=None) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self.setWindowTitle("档案与报表中心")
        self.resize(1220, 760)

        self.tip_label = QLabel("统一查看人员档案、出入汇总、告警记录和区域停留摘要，可导出当前页为 CSV")
        self.tabs = QTabWidget()
        self.table_widgets: dict[str, QTableWidget] = {}

        self._build_tabs()

        self.refresh_button = QPushButton("刷新全部")
        self.refresh_button.clicked.connect(self.load_all)
        self.export_button = QPushButton("导出当前页 CSV")
        self.export_button.clicked.connect(self.export_current_tab)

        button_layout = QHBoxLayout()
        button_layout.addStretch(1)
        button_layout.addWidget(self.refresh_button)
        button_layout.addWidget(self.export_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tip_label)
        layout.addLayout(button_layout)
        layout.addWidget(self.tabs)

        self.load_all()

    def _build_tabs(self) -> None:
        self._add_tab(
            key="person_archive",
            title="人员档案",
            headers=["人员编号", "姓名", "类型", "部门", "岗位", "最近进入", "最近离开", "最近出现", "告警次数"],
        )
        self._add_tab(
            key="daily_access",
            title="每日出入汇总",
            headers=["日期", "姓名", "类型", "进入次数", "离开次数", "最近进入", "最近离开"],
        )
        self._add_tab(
            key="alert_record",
            title="告警记录",
            headers=["时间", "等级", "类型", "人员", "区域", "描述", "快照"],
        )
        self._add_tab(
            key="region_dwell",
            title="区域停留摘要",
            headers=["姓名", "类型", "区域", "首次出现", "最后出现", "采样点数", "跨度(秒)"],
        )

    def _add_tab(self, key: str, title: str, headers: list[str]) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)

        header = table.horizontalHeader()
        for column in range(len(headers)):
            if column < max(1, len(headers) - 2):
                header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
            else:
                header.setSectionResizeMode(column, QHeaderView.Stretch)

        layout.addWidget(table)
        self.tabs.addTab(page, title)
        self.table_widgets[key] = table

    def load_all(self) -> None:
        self._load_person_archives()
        self._load_daily_access_summary()
        self._load_alert_records()
        self._load_region_dwell_summary()

    def _load_person_archives(self) -> None:
        rows = self.pipeline.list_person_archives(limit=300)
        values = []
        for row in rows:
            values.append([
                row.get("person_code", ""),
                row.get("name", ""),
                PERSON_TYPE_LABELS.get(row.get("person_type", "unknown"), row.get("person_type", "unknown")),
                row.get("department", "") or "-",
                row.get("position", "") or "-",
                row.get("last_enter_time", "") or "-",
                row.get("last_exit_time", "") or "-",
                row.get("last_seen_time", "") or "-",
                str(row.get("alert_count", 0)),
            ])
        self._fill_table(self.table_widgets["person_archive"], values)

    def _load_daily_access_summary(self) -> None:
        rows = self.pipeline.list_daily_access_summary(limit=300)
        values = []
        for row in rows:
            values.append([
                row.get("stat_date", ""),
                row.get("person_name", "") or "未知人员",
                PERSON_TYPE_LABELS.get(row.get("person_type", "unknown"), row.get("person_type", "unknown")),
                str(row.get("enter_count", 0)),
                str(row.get("exit_count", 0)),
                row.get("latest_enter_time", "") or "-",
                row.get("latest_exit_time", "") or "-",
            ])
        self._fill_table(self.table_widgets["daily_access"], values)

    def _load_alert_records(self) -> None:
        rows = self.pipeline.list_recent_alert_records(limit=300)
        values = []
        for row in rows:
            values.append([
                row.get("created_at", ""),
                ALERT_LEVEL_LABELS.get(row.get("alert_level", "medium"), row.get("alert_level", "medium")),
                ALERT_CODE_LABELS.get(row.get("alert_code", ""), row.get("alert_code", "")),
                row.get("person_name", "") or "未知人员",
                row.get("region_name", "") or "-",
                row.get("description", "") or "-",
                row.get("snapshot_path", "") or "-",
            ])
        self._fill_table(self.table_widgets["alert_record"], values)

    def _load_region_dwell_summary(self) -> None:
        rows = self.pipeline.list_region_dwell_summary(limit=300)
        values = []
        for row in rows:
            values.append([
                row.get("person_name", "") or "未知人员",
                PERSON_TYPE_LABELS.get(row.get("person_type", "unknown"), row.get("person_type", "unknown")),
                row.get("region_name", "") or "-",
                row.get("first_seen_time", "") or "-",
                row.get("last_seen_time", "") or "-",
                str(row.get("sample_count", 0)),
                str(max(0, row.get("span_seconds", 0) or 0)),
            ])
        self._fill_table(self.table_widgets["region_dwell"], values)

    def _fill_table(self, table: QTableWidget, values: list[list[str]]) -> None:
        table.setRowCount(len(values))
        for row_index, row_values in enumerate(values):
            for column_index, value in enumerate(row_values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(str(value))
                table.setItem(row_index, column_index, item)

    def export_current_tab(self) -> None:
        current_index = self.tabs.currentIndex()
        current_widget = self.tabs.widget(current_index)
        current_title = self.tabs.tabText(current_index)
        table = current_widget.findChild(QTableWidget)
        if table is None:
            QMessageBox.information(self, "提示", "当前页没有可导出的表格数据")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 CSV",
            f"{current_title}.csv",
            "CSV Files (*.csv)",
        )
        if not file_path:
            return

        with open(file_path, "w", newline="", encoding="utf-8-sig") as output_file:
            writer = csv.writer(output_file)
            headers = [table.horizontalHeaderItem(column).text() for column in range(table.columnCount())]
            writer.writerow(headers)
            for row in range(table.rowCount()):
                writer.writerow([
                    table.item(row, column).text() if table.item(row, column) is not None else ""
                    for column in range(table.columnCount())
                ])

        QMessageBox.information(self, "导出成功", f"已导出到：{file_path}")
