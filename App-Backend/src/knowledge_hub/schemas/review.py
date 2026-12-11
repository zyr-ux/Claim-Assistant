from pydantic import BaseModel


class ReviewRequestCreate(BaseModel):
    claim_id: str
    thread_id: str
    ai_recommendation: str
    summary: str
    idempotency_key: str


class ReviewDecision(BaseModel):
    decision: str
    reviewer_id: str
    reason: str | None = None
