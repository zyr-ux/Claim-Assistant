from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from claim_assistant.config.database import get_session_factory
from claim_assistant.models import AuditEvent


def insert_audit_event(
    session: Session,
    case_id: str,
    event_type: str,
    actor: str,
    details: dict[str, Any],
) -> None:
    session.add(
        AuditEvent(
            case_id=case_id,
            event_type=event_type,
            actor=actor,
            details=details,
            created_at=datetime.now(UTC).isoformat(),
        )
    )


def append_audit_event(
    case_id: str,
    event_type: str,
    actor: str,
    details: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    with get_session_factory(db_path).begin() as session:
        insert_audit_event(session, case_id, event_type, actor, details)


def get_audit_timeline(case_id: str, db_path: Path | None = None) -> list[AuditEvent]:
    statement = select(AuditEvent).where(AuditEvent.case_id == case_id).order_by(AuditEvent.id)
    with get_session_factory(db_path)() as session:
        return list(session.scalars(statement))


def find_assessment_run(
    case_id: str, thread_id: str, assessment_id: str | None, db_path: Path | None = None
) -> str | None:
    run_id = AuditEvent.details["assessment_id"].as_string()
    statement = (
        select(run_id)
        .where(
            AuditEvent.case_id == case_id,
            AuditEvent.event_type == "preliminary_assessment",
            AuditEvent.details["thread_id"].as_string() == thread_id,
        )
        .order_by(AuditEvent.id.desc())
        .limit(1)
    )
    if assessment_id is not None:
        statement = statement.where(run_id == assessment_id)
    with get_session_factory(db_path)() as session:
        return session.scalars(statement).one_or_none()
