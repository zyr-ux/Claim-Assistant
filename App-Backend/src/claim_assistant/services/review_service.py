from pathlib import Path
from typing import Any

from claim_assistant.agents.assessment_agent.review_flow import (
    resume_human_review,
    submit_for_human_review,
)
from claim_assistant.models import AuditEvent, ReviewRequest
from claim_assistant.repositories.audit_repository import get_audit_timeline
from claim_assistant.repositories.review_repository import get_review_by_id, list_reviews
from claim_assistant.tools.claims import get_claim_details

VALID_REVIEW_DECISIONS = {"approve", "reject", "request_more_information"}


def submit_claim_for_review(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    actor: str = "claims_officer",
    db_path: Path | None = None,
    *,
    assessment_id: str | None = None,
    graph: Any = None,
) -> dict[str, Any]:
    if not claim_id.strip() or not thread_id.strip() or not idempotency_key.strip():
        return {
            "ok": False,
            "error_code": "INVALID_INPUT",
            "message": "claim_id, thread_id, and idempotency_key are required",
        }

    claim = get_claim_details(claim_id=claim_id.strip())
    if not claim.get("ok"):
        return claim

    review = submit_for_human_review(
        claim_id=claim_id.strip(),
        thread_id=thread_id.strip(),
        ai_recommendation=ai_recommendation,
        summary=summary,
        idempotency_key=idempotency_key.strip(),
        actor=actor,
        db_path=db_path,
        assessment_id=assessment_id,
        graph=graph,
    )
    if isinstance(review, dict):
        return review
    return {"ok": True, "review": review}


def submit_review_decision(
    review_id: str,
    thread_id: str | None,
    decision: str,
    reviewer_id: str,
    reason: str | None = None,
    graph: Any = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    if decision not in VALID_REVIEW_DECISIONS:
        return {
            "ok": False,
            "error_code": "INVALID_DECISION",
            "message": "decision must be approve, reject, or request_more_information",
        }

    return resume_human_review(
        review_id=review_id,
        thread_id=thread_id,
        decision=decision,
        reviewer_id=reviewer_id,
        reason=reason,
        graph=graph,
        db_path=db_path,
    )


def get_review_details(review_id: str, db_path: Path | None = None) -> dict[str, Any]:
    review = get_review_by_id(review_id=review_id, db_path=db_path)
    if review is None:
        return {"ok": False, "error_code": "REVIEW_NOT_FOUND"}
    return {"ok": True, "review": review}


def list_review_requests(
    status: str | None = None,
    db_path: Path | None = None,
) -> list[ReviewRequest]:
    return list_reviews(status=status, db_path=db_path)


def get_case_audit_timeline(case_id: str, db_path: Path | None = None) -> list[AuditEvent]:
    return get_audit_timeline(case_id=case_id, db_path=db_path)
