from pydantic import BaseModel, Field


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


class HealthResponse(BaseModel):
    status: str
    sqlite_ready: bool
    chroma_ready: bool
    details: dict[str, str] = Field(default_factory=dict)
