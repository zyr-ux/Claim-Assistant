import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select, update

from claim_assistant.config.database import get_checkpointer, get_session_factory
from claim_assistant.models import Thread, ThreadMessage


def create_thread(
    mode: str,
    role: str,
    title: str | None = None,
    claim_id: str | None = None,
    db_path: Path | None = None,
) -> Thread:
    prefix = "chat"
    default_title = "New Policy Chat"
    if mode == "assessment":
        prefix = "assess"
        default_title = "New Claim Assessment"

    now = datetime.now(UTC).isoformat()
    thread = Thread(
        thread_id=f"{prefix}-{uuid.uuid4().hex[:8]}",
        mode=mode,
        title=(title or "").strip() or default_title,
        role=role,
        claim_id=claim_id,
        created_at=now,
        updated_at=now,
    )
    with get_session_factory(db_path).begin() as session:
        session.add(thread)
        return thread


def list_threads(limit: int = 30, db_path: Path | None = None) -> list[Thread]:
    statement = select(Thread).order_by(Thread.updated_at.desc()).limit(limit)
    with get_session_factory(db_path)() as session:
        return list(session.scalars(statement))


def get_thread(thread_id: str, db_path: Path | None = None) -> Thread | None:
    with get_session_factory(db_path)() as session:
        return session.get(Thread, thread_id)


def update_thread_meta(
    thread_id: str,
    title: str | None = None,
    claim_id: str | None = None,
    db_path: Path | None = None,
) -> Thread | None:
    changes = {"updated_at": datetime.now(UTC).isoformat()}
    if title is not None:
        changes["title"] = title
    if claim_id is not None:
        changes["claim_id"] = claim_id

    statement = update(Thread).where(Thread.thread_id == thread_id).values(**changes).returning(Thread)
    with get_session_factory(db_path).begin() as session:
        return session.scalars(statement).one_or_none()


def append_thread_message(
    thread_id: str,
    sender: str,
    content: str,
    payload: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> ThreadMessage | None:
    now = datetime.now(UTC).isoformat()
    touch_thread = (
        update(Thread).where(Thread.thread_id == thread_id).values(updated_at=now).returning(Thread.thread_id)
    )
    with get_session_factory(db_path).begin() as session:
        if session.scalars(touch_thread).one_or_none() is None:
            return None

        message = ThreadMessage(
            thread_id=thread_id,
            sender=sender,
            content=content,
            payload=json.loads(json.dumps(payload if payload is not None else {}, default=str)),
            created_at=now,
        )
        session.add(message)
        return message


def get_thread_messages(thread_id: str, db_path: Path | None = None) -> list[ThreadMessage]:
    statement = select(ThreadMessage).where(ThreadMessage.thread_id == thread_id).order_by(ThreadMessage.id)
    with get_session_factory(db_path)() as session:
        return list(session.scalars(statement))


def delete_thread(thread_id: str, db_path: Path | None = None) -> bool:
    statement = delete(Thread).where(Thread.thread_id == thread_id).returning(Thread.thread_id)
    with get_session_factory(db_path).begin() as session:
        deleted_id = session.scalars(statement).one_or_none()

    if deleted_id is None:
        return False
    get_checkpointer(db_path).delete_thread(deleted_id)
    return True
