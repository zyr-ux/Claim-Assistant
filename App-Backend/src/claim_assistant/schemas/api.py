from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class IngestRequest(BaseModel):
    document_id: str | None = None


class KnowledgeQueryRequest(BaseModel):
    question: str
    source_types: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = None


class PreliminaryAssessmentRequest(BaseModel):
    thread_id: str
    max_steps: int = Field(default=10, ge=1, le=25)
    stream: bool = False


class SubmitReviewBody(BaseModel):
    thread_id: str
    ai_recommendation: str
    summary: str
    idempotency_key: str
    assessment_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    sqlite_ready: bool
    chroma_ready: bool
    details: dict[str, str] = Field(default_factory=dict)


class CreateThreadRequest(BaseModel):
    mode: Literal["chat", "assessment"]
    title: str | None = None
    claim_id: str | None = None


class UpdateThreadRequest(BaseModel):
    title: str | None = None
    claim_id: str | None = None


class AppendMessageRequest(BaseModel):
    sender: str = Field(min_length=1)
    content: str
    payload: dict[str, Any] = Field(default_factory=dict)


class ThreadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    thread_id: str
    mode: str
    title: str
    role: str
    claim_id: str | None
    created_at: str
    updated_at: str


class ThreadListResponse(BaseModel):
    threads: list[ThreadResponse]


class ThreadMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    thread_id: str
    sender: str
    content: str
    payload: dict[str, Any]
    created_at: str


class ThreadMessageListResponse(BaseModel):
    messages: list[ThreadMessageResponse]


class DeleteThreadResponse(BaseModel):
    deleted: bool
    thread_id: str
