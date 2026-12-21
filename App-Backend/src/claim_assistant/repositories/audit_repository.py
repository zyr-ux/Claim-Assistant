import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claim_assistant.config.database import get_sqlite_connection


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    conn = get_sqlite_connection(db_path)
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
    conn.commit()
    return conn


def append_audit_event(
    case_id: str,
    event_type: str,
    actor: str,
    details: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    conn = _connect(db_path)
    try:
        now = datetime.now(UTC).isoformat()
        conn.execute(
            """
            INSERT INTO audit_events (case_id, event_type, actor, details_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (case_id, event_type, actor, json.dumps(details), now),
        )
        conn.commit()
    finally:
        conn.close()


def get_audit_timeline(case_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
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
