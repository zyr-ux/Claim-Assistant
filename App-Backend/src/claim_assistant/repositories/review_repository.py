import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claim_assistant.config.database import get_sqlite_connection


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    conn = get_sqlite_connection(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS review_requests (
            review_id TEXT PRIMARY KEY,
            claim_id TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            ai_recommendation TEXT NOT NULL,
            summary TEXT NOT NULL,
            status TEXT NOT NULL,
            decision TEXT,
            reviewer_id TEXT,
            reason TEXT,
            idempotency_key TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def create_review_request(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    db_path: Path | None = None,
) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT * FROM review_requests WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing is not None:
            if str(existing["claim_id"]) != claim_id:
                return {
                    "ok": False,
                    "error_code": "IDEMPOTENCY_CONFLICT",
                    "message": "idempotency_key already used for a different claim",
                }
            return dict(existing)

        review_id = "REV-" + uuid.uuid4().hex[:8].upper()
        now = datetime.now(UTC).isoformat()
        conn.execute(
            """
            INSERT INTO review_requests (
                review_id, claim_id, thread_id, ai_recommendation, summary,
                status, idempotency_key, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                claim_id,
                thread_id,
                ai_recommendation,
                summary,
                "pending",
                idempotency_key,
                now,
                now,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM review_requests WHERE review_id = ?",
            (review_id,),
        ).fetchone()
        if row is None:
            return {}
        return dict(row)
    finally:
        conn.close()


def update_review_decision(
    review_id: str,
    decision: str,
    reviewer_id: str,
    reason: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT * FROM review_requests WHERE review_id = ?",
            (review_id,),
        ).fetchone()
        if existing is None or str(existing["status"]) != "pending":
            return None

        now = datetime.now(UTC).isoformat()
        conn.execute(
            """
            UPDATE review_requests
            SET status = ?, decision = ?, reviewer_id = ?, reason = ?, updated_at = ?
            WHERE review_id = ? AND status = ?
            """,
            ("completed", decision, reviewer_id, reason, now, review_id, "pending"),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM review_requests WHERE review_id = ?",
            (review_id,),
        ).fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def get_review_by_id(review_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM review_requests WHERE review_id = ?",
            (review_id,),
        ).fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def list_reviews(
    status: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        if status is not None and status.strip():
            rows = conn.execute(
                "SELECT * FROM review_requests WHERE status = ? ORDER BY created_at DESC",
                (status.strip(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM review_requests ORDER BY created_at DESC",
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            items.append(dict(row))
        return items
    finally:
        conn.close()
