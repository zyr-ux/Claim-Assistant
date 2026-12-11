from typing import Any

from knowledge_hub.retrieval.retriever import hybrid_retrieve


def compute_recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    top_ids = set(retrieved_doc_ids[:k])
    hits = 0
    for doc_id in expected_doc_ids:
        if doc_id in top_ids:
            hits += 1
    return hits / len(expected_doc_ids)


def compute_mrr(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    expected_set = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            return 1.0 / rank
    return 0.0


def test_retrieval_basic_metrics() -> None:
    corpus_chunks: list[dict[str, Any]] = [
        {
            "chunk_id": "POL-001-chunk-0",
            "text": "Comprehensive motor policy covers accidental own-damage and windscreen glass.",
            "metadata": {"document_id": "POL-001", "source_type": "policy", "access_level": "shared"},
        },
        {
            "chunk_id": "SOP-002-chunk-0",
            "text": "Accident evidence requires front and close-up damage photographs.",
            "metadata": {"document_id": "SOP-002", "source_type": "sop", "access_level": "shared"},
        },
        {
            "chunk_id": "HIST-001-chunk-0",
            "text": "Historical claim summary for senior claims reviewer.",
            "metadata": {
                "document_id": "HIST-001",
                "source_type": "historical_claim",
                "access_level": "claims_reviewer",
            },
        },
    ]

    results = hybrid_retrieve(
        query="windscreen coverage",
        role="claims_officer",
        top_k=5,
        corpus_chunks=corpus_chunks,
    )
    retrieved_ids: list[str] = []
    for item in results:
        retrieved_ids.append(str(item["metadata"]["document_id"]))

    recall = compute_recall_at_k(retrieved_ids, ["POL-001"], k=5)
    mrr = compute_mrr(retrieved_ids, ["POL-001"])
    assert recall == 1.0
    assert mrr > 0.0
    assert "HIST-001" not in retrieved_ids
