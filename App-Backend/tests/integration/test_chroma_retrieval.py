from pathlib import Path
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from claim_assistant.ingestion.indexer import index_documents, reindex_document
from claim_assistant.retrieval import retriever
from claim_assistant.retrieval.retriever import hybrid_retrieve
from claim_assistant.schemas.documents import DocumentChunk


class _OfflineEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, float("windscreen" in text.lower())]


def test_chroma_index_and_hybrid_retrieve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chroma_dir = tmp_path / "chroma"
    collection_name = "test_claim_assistant_rag"
    embeddings = _OfflineEmbeddings()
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
        embeddings_client=embeddings,
    )
    assert count == 2

    officer_results = hybrid_retrieve(
        query="windscreen coverage",
        role="claims_officer",
        top_k=5,
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
    )
    assert len(officer_results) >= 1
    assert officer_results[0]["metadata"]["document_id"] == "POL-001"
    for item in officer_results:
        assert item["metadata"]["access_level"] != "reviewer"

    build_lexical_retriever = retriever.build_lexical_retriever
    builds: list[str] = []

    def track_lexical_build(**kwargs: Any) -> BaseRetriever | None:
        builds.append(kwargs["role"])
        return build_lexical_retriever(**kwargs)

    monkeypatch.setattr(retriever, "build_lexical_retriever", track_lexical_build)
    hybrid_retrieve(
        "glass damage",
        "claims_officer",
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
    )
    reviewer_results = hybrid_retrieve(
        "escalation",
        "claims_reviewer",
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
    )
    assert builds == ["claims_reviewer"]
    assert any(item["metadata"]["access_level"] == "reviewer" for item in reviewer_results)

    reindexed = reindex_document(
        document_id="POL-001",
        chunks=chunks,
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
    )
    assert reindexed == 1
    hybrid_retrieve(
        "windshield",
        "claims_officer",
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
    )
    assert builds == ["claims_reviewer", "claims_officer"]
