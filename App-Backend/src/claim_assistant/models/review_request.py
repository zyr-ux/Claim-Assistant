from sqlalchemy.orm import Mapped, mapped_column

from claim_assistant.models.base import Base


class ReviewRequest(Base):
    __tablename__ = "review_requests"

    review_id: Mapped[str] = mapped_column(primary_key=True)
    claim_id: Mapped[str]
    thread_id: Mapped[str]
    ai_recommendation: Mapped[str]
    summary: Mapped[str]
    status: Mapped[str]
    idempotency_key: Mapped[str] = mapped_column(unique=True)
    created_at: Mapped[str]
    updated_at: Mapped[str]
    decision: Mapped[str | None]
    reviewer_id: Mapped[str | None]
    reason: Mapped[str | None]
    assessment_id: Mapped[str | None] = mapped_column(unique=True)
    checkpoint_id: Mapped[str | None]
    interrupt_id: Mapped[str | None]
