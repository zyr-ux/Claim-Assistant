import json
import math
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from claim_assistant.config.settings import EVALUATION_DATA_DIR
from claim_assistant.ingestion.chunking import chunk_documents
from claim_assistant.ingestion.loaders import load_documents
from claim_assistant.ingestion.metadata import validate_metadata
from claim_assistant.ingestion.normalizer import normalise_documents
from claim_assistant.retrieval.retriever import hybrid_retrieve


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


def compute_ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    expected_set = set(expected_doc_ids)
    dcg = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected_set and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_count = min(len(expected_set), k)
    idcg = 0.0
    for rank in range(1, ideal_count + 1):
        idcg += 1.0 / math.log2(rank + 1)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def load_golden_questions() -> list[dict[str, Any]]:
    path = EVALUATION_DATA_DIR / "rag_golden_questions.json"
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _stub_empty_dense_builder(**kwargs: Any) -> BaseRetriever:
    del kwargs

    class _EmptyDenseRetriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
            del query, run_manager
            return []

    return _EmptyDenseRetriever()


def test_retrieval_basic_metrics(monkeypatch: Any) -> None:
    monkeypatch.setattr("claim_assistant.retrieval.retriever.build_dense_retriever", _stub_empty_dense_builder)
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
    ndcg = compute_ndcg_at_k(retrieved_ids, ["POL-001"], k=5)
    assert recall == 1.0
    assert mrr > 0.0
    assert ndcg > 0.0
    assert "HIST-001" not in retrieved_ids


def test_golden_questions_retrieval_scorecard(monkeypatch: Any) -> None:
    questions = load_golden_questions()
    assert len(questions) == 20

    raw_docs, _ = load_documents()
    normalised = normalise_documents(raw_docs)
    valid_docs, _ = validate_metadata(normalised)
    chunks = chunk_documents(valid_docs)

    corpus_chunks: list[dict[str, Any]] = []
    for chunk in chunks:
        corpus_chunks.append(
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
        )

    monkeypatch.setattr("claim_assistant.retrieval.retriever.build_dense_retriever", _stub_empty_dense_builder)

    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    for item in questions:
        if item.get("unanswerable"):
            continue
        results = hybrid_retrieve(
            query=str(item["question"]),
            role="claims_reviewer",
            top_k=5,
            corpus_chunks=corpus_chunks,
        )
        retrieved_ids: list[str] = []
        for res in results:
            retrieved_ids.append(str(res["metadata"]["document_id"]))

        expected_sources = item["expected_sources"]
        recalls.append(compute_recall_at_k(retrieved_ids, expected_sources, k=5))
        mrrs.append(compute_mrr(retrieved_ids, expected_sources))
        ndcgs.append(compute_ndcg_at_k(retrieved_ids, expected_sources, k=5))

    assert len(recalls) == 18
    avg_recall = sum(recalls) / len(recalls)
    avg_mrr = sum(mrrs) / len(mrrs)
    avg_ndcg = sum(ndcgs) / len(ndcgs)
    assert avg_recall >= 0.70
    assert avg_mrr >= 0.50
    assert avg_ndcg >= 0.60
