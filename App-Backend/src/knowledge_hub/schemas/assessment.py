from pydantic import BaseModel, Field


class Citation(BaseModel):
    index: int
    document_id: str
    title: str
    source_type: str
    section: str | None = None
    page: int | None = None
    snippet: str


class AssessmentResult(BaseModel):
    claim_id: str
    recommendation: str
    policy_coverage_result: str
    estimated_repair_total: float | None = None
    missing_evidence: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    summary: str
