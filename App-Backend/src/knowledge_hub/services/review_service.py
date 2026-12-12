from pathlib import Path
from typing import Any

from knowledge_hub.agents.assessment_agent.review_flow import (
    resume_human_review,
    submit_for_human_review,
)
from knowledge_hub.repositories.audit_repository import get_audit_timeline
from knowledge_hub.repositories.review_repository import get_review_by_id

VALID_REVIEW_DECISIONS = {"approve", "override", "request_more_information"}


def submit_claim_for_review(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    db_path: Path | None = None,
) -> dict[str, Any]:
    if not claim_id.strip() or not thread_id.strip() or not idempotency_key.strip():
        return {
            "ok": False,
            "error_code": "INVALID_INPUT",
            "message": "claim_id, thread_id, and idempotency_key are required",
        }

    review = submit_for_human_review(
        claim_id=claim_id.strip(),
        thread_id=thread_id.strip(),
        ai_recommendation=ai_recommendation,
        summary=summary,
        idempotency_key=idempotency_key.strip(),
        db_path=db_path,
    )
    return {"ok": True, "review": review}


def submit_review_decision(
    review_id: str,
    thread_id: str,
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
            "message": "decision must be approve, override, or request_more_information",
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


def get_case_audit_timeline(case_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    return get_audit_timeline(case_id=case_id, db_path=db_path)
