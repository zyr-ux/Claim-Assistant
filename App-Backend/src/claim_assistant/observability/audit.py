from pathlib import Path
from typing import Any

from claim_assistant.config.logging_config import get_logger
from claim_assistant.models import AuditEvent
from claim_assistant.repositories.audit_repository import append_audit_event, get_audit_timeline

logger = get_logger(__name__)


def record_tool_audit_event(
    case_id: str,
    tool_name: str,
    status: str,
    duration_ms: float,
    error_code: str | None = None,
    db_path: Path | None = None,
) -> None:
    details: dict[str, Any] = {
        "tool_name": tool_name,
        "status": status,
        "duration_ms": duration_ms,
    }
    if error_code is not None:
        details["error_code"] = error_code

    logger.info(
        "audit case_id=%s tool=%s status=%s duration_ms=%s error_code=%s",
        case_id,
        tool_name,
        status,
        duration_ms,
        error_code,
    )
    append_audit_event(
        case_id=case_id,
        event_type="tool_call",
        actor="system",
        details=details,
        db_path=db_path,
    )


def get_case_audit_events(case_id: str, db_path: Path | None = None) -> list[AuditEvent]:
    return get_audit_timeline(case_id=case_id, db_path=db_path)
