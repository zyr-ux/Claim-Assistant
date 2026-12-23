import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert

from claim_assistant.config.database import get_session_factory
from claim_assistant.models import ReviewRequest
from claim_assistant.repositories.audit_repository import insert_audit_event


def get_review_by_key(idempotency_key: str, db_path: Path | None = None) -> ReviewRequest | None:
    statement = select(ReviewRequest).where(ReviewRequest.idempotency_key == idempotency_key)
    with get_session_factory(db_path)() as session:
        return session.scalars(statement).one_or_none()


def check_review_retry(
    review: ReviewRequest, claim_id: str, thread_id: str, recommendation: str, summary: str, assessment_id: str | None
) -> ReviewRequest | dict[str, str | bool]:
    request_matches = (review.claim_id, review.thread_id, review.ai_recommendation, review.summary) == (
        claim_id,
        thread_id,
        recommendation,
        summary,
    )
    if not request_matches or (assessment_id is not None and review.assessment_id != assessment_id):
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
) -> ReviewRequest | dict[str, str | bool]:
    review_id = "REV-" + uuid.uuid4().hex[:8].upper()
    now = datetime.now(UTC).isoformat()
    statement = (
        insert(ReviewRequest)
        .values(
            review_id=review_id,
            claim_id=claim_id,
            thread_id=thread_id,
            ai_recommendation=ai_recommendation,
            summary=summary,
            status="pending",
            idempotency_key=idempotency_key,
            created_at=now,
            updated_at=now,
            assessment_id=assessment_id,
            checkpoint_id=checkpoint_id,
            interrupt_id=interrupt_id,
        )
        .on_conflict_do_nothing()
        .returning(ReviewRequest)
    )
    with get_session_factory(db_path).begin() as session:
        review = session.scalars(statement).one_or_none()
        if review is not None:
            if actor is not None:
                insert_audit_event(
                    session, claim_id, "review_requested", actor, {"review_id": review_id, "thread_id": thread_id}
                )
            return review

        existing = session.scalar(select(ReviewRequest).where(ReviewRequest.idempotency_key == idempotency_key))
        if existing is not None:
            return check_review_retry(existing, claim_id, thread_id, ai_recommendation, summary, assessment_id)

        if assessment_id is not None:
            existing_id = session.scalar(
                select(ReviewRequest.review_id).where(ReviewRequest.assessment_id == assessment_id)
            )
            if existing_id is not None:
                return {
                    "ok": False,
                    "error_code": "ASSESSMENT_ALREADY_SUBMITTED",
                    "message": "This assessment already has a review request.",
                }
        raise RuntimeError(f"Could not create review request {review_id}: review ID already exists")


def record_review_decision(
    review_id: str,
    decision: str,
    reviewer_id: str,
    reason: str | None = None,
    db_path: Path | None = None,
) -> ReviewRequest | None:
    statement = (
        update(ReviewRequest)
        .where(
            ReviewRequest.review_id == review_id,
            ReviewRequest.status == "pending",
            ReviewRequest.decision.is_(None),
        )
        .values(decision=decision, reviewer_id=reviewer_id, reason=reason, updated_at=datetime.now(UTC).isoformat())
        .returning(ReviewRequest)
    )
    with get_session_factory(db_path).begin() as session:
        review = session.scalars(statement).one_or_none()
        if review is None:
            return None
        insert_audit_event(
            session,
            review.claim_id,
            "review_decision",
            reviewer_id,
            {"review_id": review_id, "decision": decision, "reason": reason},
        )
        return review


def complete_review(review_id: str, db_path: Path | None = None) -> ReviewRequest:
    statement = (
        update(ReviewRequest)
        .where(ReviewRequest.review_id == review_id, ReviewRequest.decision.is_not(None))
        .values(status="completed", updated_at=datetime.now(UTC).isoformat())
        .returning(ReviewRequest)
    )
    with get_session_factory(db_path).begin() as session:
        return session.scalars(statement).one()


def get_review_by_id(review_id: str, db_path: Path | None = None) -> ReviewRequest | None:
    with get_session_factory(db_path)() as session:
        return session.get(ReviewRequest, review_id)


def list_reviews(status: str | None = None, db_path: Path | None = None) -> list[ReviewRequest]:
    statement = select(ReviewRequest).order_by(ReviewRequest.created_at.desc())
    if status is not None and status.strip():
        statement = statement.where(ReviewRequest.status == status.strip())
    with get_session_factory(db_path)() as session:
        return list(session.scalars(statement))
