from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import Lock

from app.entities import AlertRecord, PersonProfile


class DatabaseManager:
    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._initialize_tables()

    def _initialize_tables(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS person_profile (
            person_code TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            person_type TEXT NOT NULL,
            department TEXT DEFAULT '',
            position TEXT DEFAULT '',
            remark TEXT DEFAULT '',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS track_event (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_index INTEGER NOT NULL,
            track_id INTEGER NOT NULL,
            person_code TEXT DEFAULT '',
            person_name TEXT DEFAULT '',
            person_type TEXT DEFAULT 'unknown',
            region_name TEXT DEFAULT '',
            x1 INTEGER NOT NULL,
            y1 INTEGER NOT NULL,
            x2 INTEGER NOT NULL,
            y2 INTEGER NOT NULL,
            event_time TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS alert_record (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            alert_code TEXT NOT NULL,
            alert_level TEXT NOT NULL,
            description TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            person_code TEXT DEFAULT '',
            person_name TEXT DEFAULT '',
            person_type TEXT DEFAULT 'unknown',
            region_name TEXT DEFAULT '',
            snapshot_path TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        """
        with self._lock:
            self._connection.executescript(schema)
            self._connection.commit()

    def upsert_people(self, people: list[PersonProfile]) -> None:
        sql = """
        INSERT INTO person_profile (
            person_code, name, person_type, department, position, remark
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(person_code) DO UPDATE SET
            name=excluded.name,
            person_type=excluded.person_type,
            department=excluded.department,
            position=excluded.position,
            remark=excluded.remark
        """
        values = [
            (
                person.person_code,
                person.name,
                person.person_type,
                person.department,
                person.position,
                person.remark,
            )
            for person in people
        ]
        with self._lock:
            self._connection.executemany(sql, values)
            self._connection.commit()

    def log_track_event(
        self,
        frame_index: int,
        track_id: int,
        person_code: str,
        person_name: str,
        person_type: str,
        region_name: str,
        bbox: tuple[int, int, int, int],
        event_time: str,
    ) -> None:
        sql = """
        INSERT INTO track_event (
            frame_index, track_id, person_code, person_name, person_type, region_name,
            x1, y1, x2, y2, event_time
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        x1, y1, x2, y2 = bbox
        with self._lock:
            self._connection.execute(
                sql,
                (
                    frame_index,
                    track_id,
                    person_code,
                    person_name,
                    person_type,
                    region_name,
                    x1,
                    y1,
                    x2,
                    y2,
                    event_time,
                ),
            )
            self._connection.commit()

    def log_alert(self, alert: AlertRecord) -> None:
        sql = """
        INSERT INTO alert_record (
            alert_code, alert_level, description, track_id, person_code,
            person_name, person_type, region_name, snapshot_path, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._lock:
            self._connection.execute(
                sql,
                (
                    alert.alert_code,
                    alert.alert_level,
                    alert.description,
                    alert.track_id,
                    alert.person_code,
                    alert.person_name,
                    alert.person_type,
                    alert.region_name,
                    alert.snapshot_path,
                    alert.created_at.isoformat(timespec="seconds"),
                ),
            )
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

