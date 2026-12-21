import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claim_assistant.config.database import get_checkpointer, get_sqlite_connection


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    conn = get_sqlite_connection(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS threads (
            thread_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            title TEXT NOT NULL,
            role TEXT NOT NULL,
            claim_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS thread_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            sender TEXT NOT NULL,
            content TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def create_thread(
    mode: str,
    role: str,
    title: str | None = None,
    claim_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    prefix = "chat"
    default_title = "New Policy Chat"
    if mode == "assessment":
        prefix = "assess"
        default_title = "New Claim Assessment"

    effective_title = default_title
    if title is not None and title.strip():
        effective_title = title.strip()

    thread_id = f"{prefix}-{uuid.uuid4().hex[:8]}"
    now = datetime.now(UTC).isoformat()

    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO threads (thread_id, mode, title, role, claim_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (thread_id, mode, effective_title, role, claim_id, now, now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row is None:
            return {}
        return dict(row)
    finally:
        conn.close()


def list_threads(
    limit: int = 30,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM threads ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            items.append(dict(row))
        return items
    finally:
        conn.close()


def get_thread(thread_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def update_thread_meta(
    thread_id: str,
    title: str | None = None,
    claim_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT * FROM threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if existing is None:
            return None

        now = datetime.now(UTC).isoformat()
        assignments: list[str] = []
        params: list[str] = []
        if title is not None:
            assignments.append("title = ?")
            params.append(title)
        if claim_id is not None:
            assignments.append("claim_id = ?")
            params.append(claim_id)
        assignments.append("updated_at = ?")
        params.append(now)
        params.append(thread_id)
        sql = f"UPDATE threads SET {', '.join(assignments)} WHERE thread_id = ?"
        conn.execute(sql, tuple(params))
        conn.commit()
        row = conn.execute(
            "SELECT * FROM threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def append_thread_message(
    thread_id: str,
    sender: str,
    content: str,
    payload: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT thread_id FROM threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if existing is None:
            return None

        now = datetime.now(UTC).isoformat()
        payload_data: dict[str, Any] = {}
        if payload is not None:
            payload_data = payload
        cursor = conn.execute(
            """
            INSERT INTO thread_messages (thread_id, sender, content, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (thread_id, sender, content, json.dumps(payload_data, default=str), now),
        )
        conn.execute(
            "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
            (now, thread_id),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM thread_messages WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        return item
    finally:
        conn.close()


def get_thread_messages(
    thread_id: str,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM thread_messages WHERE thread_id = ? ORDER BY id ASC",
            (thread_id,),
        ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            messages.append(item)
        return messages
    finally:
        conn.close()


def delete_thread(thread_id: str, db_path: Path | None = None) -> bool:
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM thread_messages WHERE thread_id = ?", (thread_id,))
        cursor = conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
        conn.commit()
        deleted = cursor.rowcount > 0
    finally:
        conn.close()

    if deleted:
        checkpointer = get_checkpointer(db_path)
        checkpointer.delete_thread(thread_id)
    return deleted
