from pathlib import Path

from claim_assistant.ingestion.indexer import index_documents, reindex_document
from claim_assistant.retrieval.retriever import hybrid_retrieve
from claim_assistant.schemas.documents import DocumentChunk


def test_chroma_index_and_hybrid_retrieve(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    collection_name = "test_claim_assistant_rag"
    chunks = [
        DocumentChunk(
            chunk_id="POL-001-chunk-0",
            document_id="POL-001",
            text="Comprehensive motor policy covers accidental own-damage and windscreen glass.",
            metadata={
                "document_id": "POL-001",
                "source_type": "policy",
                "title": "Comprehensive Motor Policy",
                "effective_date": "2026-01-01",
                "version": "1.0",
                "department": "motor_claims",
                "access_level": "shared",
                "chunk_index": 0,
            },
        ),
        DocumentChunk(
            chunk_id="SOP-005-chunk-0",
            document_id="SOP-005",
            text="Escalation and fraud indicators require senior claims reviewer sign-off.",
            metadata={
                "document_id": "SOP-005",
                "source_type": "sop",
                "title": "Escalation SOP",
                "effective_date": "2026-01-01",
                "version": "1.0",
                "department": "motor_claims",
                "access_level": "reviewer",
                "chunk_index": 0,
            },
        ),
    ]

    count = index_documents(
        chunks=chunks,
        collection_name=collection_name,
        persist_dir=chroma_dir,
    )
    assert count == 2

    officer_results = hybrid_retrieve(
        query="windscreen coverage",
        role="claims_officer",
        top_k=5,
        collection_name=collection_name,
        persist_dir=chroma_dir,
    )
    assert len(officer_results) >= 1
    assert officer_results[0]["metadata"]["document_id"] == "POL-001"
    for item in officer_results:
        assert item["metadata"]["access_level"] != "reviewer"

    reindexed = reindex_document(
        document_id="POL-001",
        chunks=chunks,
        collection_name=collection_name,
        persist_dir=chroma_dir,
    )
    assert reindexed == 1
