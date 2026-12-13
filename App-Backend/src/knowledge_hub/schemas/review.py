from pydantic import BaseModel


class ReviewDecision(BaseModel):
    decision: str
    reviewer_id: str
    reason: str | None = None
