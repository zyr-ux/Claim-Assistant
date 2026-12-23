import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claim_assistant.config.database import get_sqlite_connection
from claim_assistant.repositories.audit_repository import insert_audit_event

_CHECKPOINT_COLUMNS = ("assessment_id", "checkpoint_id", "interrupt_id")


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
            updated_at TEXT NOT NULL,
            assessment_id TEXT,
            checkpoint_id TEXT,
            interrupt_id TEXT
        )
        """
    )
    conn.commit()
    columns: set[str] = set()
    for row in conn.execute("PRAGMA table_info(review_requests)"):
        columns.add(row["name"])
    if not set(_CHECKPOINT_COLUMNS).issubset(columns):
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            columns = set()
            for row in conn.execute("PRAGMA table_info(review_requests)"):
                columns.add(row["name"])
            for column in _CHECKPOINT_COLUMNS:
                if column not in columns:
                    conn.execute(f"ALTER TABLE review_requests ADD COLUMN {column} TEXT")
    return conn


def get_review_by_key(idempotency_key: str, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM review_requests WHERE idempotency_key = ?", (idempotency_key,)
        ).fetchone()
        if row is not None:
            return dict(row)
        return None
    finally:
        conn.close()


def check_review_retry(
    review: dict[str, Any], claim_id: str, thread_id: str, recommendation: str, summary: str, assessment_id: str | None
) -> dict[str, Any]:
    if (
        (review["claim_id"], review["thread_id"], review["ai_recommendation"], review["summary"])
        != (claim_id, thread_id, recommendation, summary)
        or (assessment_id is not None and review["assessment_id"] != assessment_id)
    ):
        return {
            "ok": False,
            "error_code": "IDEMPOTENCY_CONFLICT",
            "message": "This idempotency key belongs to a different review submission.",
        }
    return review


def create_review_request(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    db_path: Path | None = None,
    *,
    assessment_id: str | None = None,
    checkpoint_id: str | None = None,
    interrupt_id: str | None = None,
    actor: str | None = None,
) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT * FROM review_requests WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing is not None:
            return check_review_retry(dict(existing), claim_id, thread_id, ai_recommendation, summary, assessment_id)

        if assessment_id is not None:
            existing_run = conn.execute(
                "SELECT review_id FROM review_requests WHERE assessment_id = ?", (assessment_id,)
            ).fetchone()
            if existing_run is not None:
                return {
                    "ok": False,
                    "error_code": "ASSESSMENT_ALREADY_SUBMITTED",
                    "message": "This assessment already has a review request.",
                }

        review_id = "REV-" + uuid.uuid4().hex[:8].upper()
        now = datetime.now(UTC).isoformat()
        row = conn.execute(
            """
            INSERT INTO review_requests (
                review_id, claim_id, thread_id, ai_recommendation, summary,
                status, idempotency_key, created_at, updated_at, assessment_id, checkpoint_id, interrupt_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING *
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
                assessment_id,
                checkpoint_id,
                interrupt_id,
            ),
        ).fetchone()
        if actor is not None:
            insert_audit_event(
                conn, claim_id, "review_requested", actor, {"review_id": review_id, "thread_id": thread_id}
            )
        conn.commit()
        return dict(row)
    finally:
        conn.close()


def record_review_decision(
    review_id: str,
    decision: str,
    reviewer_id: str,
    reason: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            UPDATE review_requests
            SET decision = ?, reviewer_id = ?, reason = ?, updated_at = ?
            WHERE review_id = ? AND status = 'pending' AND decision IS NULL
            RETURNING *
            """,
            (decision, reviewer_id, reason, datetime.now(UTC).isoformat(), review_id),
        ).fetchone()
        if row is None:
            return None
        insert_audit_event(
            conn,
            row["claim_id"],
            "review_decision",
            reviewer_id,
            {"review_id": review_id, "decision": decision, "reason": reason},
        )
        conn.commit()
        return dict(row)
    finally:
        conn.close()


def complete_review(review_id: str, db_path: Path | None = None) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            UPDATE review_requests SET status = 'completed', updated_at = ?
            WHERE review_id = ? AND decision IS NOT NULL RETURNING *
            """,
            (datetime.now(UTC).isoformat(), review_id),
        ).fetchone()
        conn.commit()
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
