from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    document_id: str
    source_type: str
    title: str
    effective_date: str
    version: str
    department: str
    access_level: str
    page: int | None = None
    section: str | None = None


class RawDocument(BaseModel):
    document_id: str
    text: str
    metadata: dict[str, str | int | None]


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, str | int]


class IngestionReport(BaseModel):
    total_files_scanned: int = 0
    loaded_documents: int = 0
    rejected_documents: int = 0
    total_chunks_indexed: int = 0
    errors: list[str] = Field(default_factory=list)
