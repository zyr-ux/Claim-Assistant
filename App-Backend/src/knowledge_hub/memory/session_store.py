import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from knowledge_hub.config.database import get_sqlite_connection


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    conn = get_sqlite_connection(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def append_message(
    session_id: str,
    role: str,
    content: str,
    db_path: Path | None = None,
) -> None:
    conn = _connect(db_path)
    try:
        now = datetime.now(UTC).isoformat()
        conn.execute(
            "INSERT INTO session_messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, now),
        )
        conn.commit()
    finally:
        conn.close()


def get_session_history(
    session_id: str,
    limit: int = 10,
    db_path: Path | None = None,
) -> list[dict[str, str]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT role, content FROM session_messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
        messages: list[dict[str, str]] = []
        for row in reversed(rows):
            messages.append({"role": str(row["role"]), "content": str(row["content"])})
        return messages
    finally:
        conn.close()
