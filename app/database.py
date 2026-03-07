from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import Lock

from app.entities import AccessEventRecord, AlertRecord, InteractionEventRecord, PersonProfile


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

        CREATE TABLE IF NOT EXISTS access_event (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            person_code TEXT DEFAULT '',
            person_name TEXT DEFAULT '',
            person_type TEXT DEFAULT 'unknown',
            region_name TEXT DEFAULT '',
            from_region TEXT DEFAULT '',
            to_region TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS interaction_event (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            region_name TEXT DEFAULT '',
            track_id_a INTEGER NOT NULL,
            track_id_b INTEGER NOT NULL,
            person_code_a TEXT DEFAULT '',
            person_name_a TEXT DEFAULT '',
            person_type_a TEXT DEFAULT 'unknown',
            person_code_b TEXT DEFAULT '',
            person_name_b TEXT DEFAULT '',
            person_type_b TEXT DEFAULT 'unknown',
            duration_seconds INTEGER DEFAULT 0,
            distance_px INTEGER DEFAULT 0,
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

    def log_access_event(self, event: AccessEventRecord) -> None:
        sql = """
        INSERT INTO access_event (
            event_type, track_id, person_code, person_name, person_type,
            region_name, from_region, to_region, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._lock:
            self._connection.execute(
                sql,
                (
                    event.event_type,
                    event.track_id,
                    event.person_code,
                    event.person_name,
                    event.person_type,
                    event.region_name,
                    event.from_region,
                    event.to_region,
                    event.created_at.isoformat(timespec="seconds"),
                ),
            )
            self._connection.commit()

    def list_recent_access_events(self, limit: int = 100) -> list[dict]:
        sql = """
        SELECT event_type, track_id, person_code, person_name, person_type,
               region_name, from_region, to_region, created_at
        FROM access_event
        ORDER BY id DESC
        LIMIT ?
        """
        with self._lock:
            rows = self._connection.execute(sql, (limit,)).fetchall()
        return [dict(row) for row in rows]

    def log_interaction_event(self, event: InteractionEventRecord) -> None:
        sql = """
        INSERT INTO interaction_event (
            event_type, region_name, track_id_a, track_id_b,
            person_code_a, person_name_a, person_type_a,
            person_code_b, person_name_b, person_type_b,
            duration_seconds, distance_px, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._lock:
            self._connection.execute(
                sql,
                (
                    event.event_type,
                    event.region_name,
                    event.track_id_a,
                    event.track_id_b,
                    event.person_code_a,
                    event.person_name_a,
                    event.person_type_a,
                    event.person_code_b,
                    event.person_name_b,
                    event.person_type_b,
                    event.duration_seconds,
                    event.distance_px,
                    event.created_at.isoformat(timespec="seconds"),
                ),
            )
            self._connection.commit()

    def list_recent_interaction_events(self, limit: int = 100) -> list[dict]:
        sql = """
        SELECT event_type, region_name, track_id_a, track_id_b,
               person_code_a, person_name_a, person_type_a,
               person_code_b, person_name_b, person_type_b,
               duration_seconds, distance_px, created_at
        FROM interaction_event
        ORDER BY id DESC
        LIMIT ?
        """
        with self._lock:
            rows = self._connection.execute(sql, (limit,)).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        with self._lock:
            self._connection.close()
