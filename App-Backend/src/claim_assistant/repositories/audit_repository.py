import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claim_assistant.config.database import get_sqlite_connection


def ensure_audit_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            actor TEXT NOT NULL,
            details_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def insert_audit_event(
    conn: sqlite3.Connection,
    case_id: str,
    event_type: str,
    actor: str,
    details: dict[str, Any],
) -> None:
    ensure_audit_table(conn)
    conn.execute(
        """
        INSERT INTO audit_events (case_id, event_type, actor, details_json, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (case_id, event_type, actor, json.dumps(details), datetime.now(UTC).isoformat()),
    )


def append_audit_event(
    case_id: str,
    event_type: str,
    actor: str,
    details: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    conn = get_sqlite_connection(db_path)
    try:
        insert_audit_event(conn, case_id, event_type, actor, details)
        conn.commit()
    finally:
        conn.close()


def get_audit_timeline(case_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = get_sqlite_connection(db_path)
    try:
        ensure_audit_table(conn)
        rows = conn.execute(
            "SELECT * FROM audit_events WHERE case_id = ? ORDER BY id ASC",
            (case_id,),
        ).fetchall()
        events: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["details"] = json.loads(item.pop("details_json"))
            events.append(item)
        return events
    finally:
        conn.close()


def find_assessment_run(
    case_id: str, thread_id: str, assessment_id: str | None, db_path: Path | None = None
) -> str | None:
    conn = get_sqlite_connection(db_path)
    try:
        ensure_audit_table(conn)
        row = conn.execute(
            """
            SELECT json_extract(details_json, '$.assessment_id') AS assessment_id
            FROM audit_events
            WHERE case_id = ? AND event_type = 'preliminary_assessment'
              AND json_extract(details_json, '$.thread_id') = ?
              AND (? IS NULL OR json_extract(details_json, '$.assessment_id') = ?)
            ORDER BY id DESC LIMIT 1
            """,
            (case_id, thread_id, assessment_id, assessment_id),
        ).fetchone()
        if row is not None:
            return row["assessment_id"]
        return None
    finally:
        conn.close()
