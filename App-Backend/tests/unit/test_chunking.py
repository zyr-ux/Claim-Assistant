from claim_assistant.ingestion.chunking import chunk_documents
from claim_assistant.ingestion.metadata import validate_metadata
from claim_assistant.ingestion.normalizer import normalise_documents
from claim_assistant.schemas.documents import RawDocument


def test_normalise_and_chunk_deterministic_ids() -> None:
    raw = RawDocument(
        document_id="POL-001",
        text="Section 1:   Coverage.\n\n\nSection 2: Exclusions.",
        metadata={
            "document_id": "POL-001",
            "source_type": "policy",
            "title": "Comprehensive Policy",
            "effective_date": "2026-01-01",
            "version": "1.0",
            "department": "motor_claims",
            "access_level": "shared",
        },
    )
    normalised = normalise_documents([raw])
    assert "   " not in normalised[0].text
    chunks = chunk_documents(normalised, chunk_size=30, chunk_overlap=5)
    assert len(chunks) >= 1
    assert chunks[0].chunk_id == "POL-001-chunk-0"


def test_validate_metadata_rejects_missing_or_invalid_date() -> None:
    valid_doc = RawDocument(
        document_id="POL-001",
        text="Valid text",
        metadata={
            "document_id": "POL-001",
            "source_type": "policy",
            "title": "Comprehensive Policy",
            "effective_date": "2026-01-01",
            "version": "1.0",
            "department": "motor_claims",
            "access_level": "shared",
        },
    )
    invalid_doc = RawDocument(
        document_id="POL-002",
        text="Invalid date",
        metadata={
            "document_id": "POL-002",
            "source_type": "policy",
            "title": "Third Party Policy",
            "effective_date": "not-a-date",
            "version": "1.0",
            "department": "motor_claims",
            "access_level": "shared",
        },
    )
    valid, errors = validate_metadata([valid_doc, invalid_doc])
    assert len(valid) == 1
    assert valid[0].document_id == "POL-001"
    assert len(errors) == 1
    assert "POL-002" in errors[0]
