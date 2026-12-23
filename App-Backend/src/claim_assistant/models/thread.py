from sqlalchemy.orm import Mapped, mapped_column

from claim_assistant.models.base import Base


class Thread(Base):
    __tablename__ = "threads"

    thread_id: Mapped[str] = mapped_column(primary_key=True)
    mode: Mapped[str]
    title: Mapped[str]
    role: Mapped[str]
    created_at: Mapped[str]
    updated_at: Mapped[str] = mapped_column(index=True)
    claim_id: Mapped[str | None]
