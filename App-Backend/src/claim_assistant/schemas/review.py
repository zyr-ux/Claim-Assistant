from typing import Any

from pydantic import BaseModel, ConfigDict


class ReviewDecision(BaseModel):
    decision: str
    reviewer_id: str
    reason: str | None = None


class ReviewRequestResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    review_id: str
    claim_id: str
    thread_id: str
    ai_recommendation: str
    summary: str
    status: str
    idempotency_key: str
    created_at: str
    updated_at: str
    decision: str | None
    reviewer_id: str | None
    reason: str | None
    assessment_id: str | None
    checkpoint_id: str | None
    interrupt_id: str | None


class ReviewResponse(BaseModel):
    ok: bool
    review: ReviewRequestResponse


class ReviewDecisionResponse(ReviewResponse):
    workflow_state: dict[str, Any]


class ReviewListResponse(BaseModel):
    reviews: list[ReviewRequestResponse]
