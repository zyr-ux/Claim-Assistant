from typing import Any

from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from claim_assistant.retrieval.dense import _document_to_chunk_dict


def ensemble_retrieve(
    retrievers: list[BaseRetriever],
    query: str,
    top_k: int = 8,
    weights: list[float] | None = None,
    c: int = 60,
) -> list[dict[str, Any]]:
    if not retrievers:
        return []

    retriever_weights = weights
    if retriever_weights is None:
        equal_weight = 1.0 / len(retrievers)
        retriever_weights = []
        for _ in retrievers:
            retriever_weights.append(equal_weight)

    ensemble = EnsembleRetriever(
        retrievers=retrievers,
        weights=retriever_weights,
        c=c,
    )
    docs: list[Document] = ensemble.invoke(query)

    results: list[dict[str, Any]] = []
    for doc in docs[:top_k]:
        results.append(_document_to_chunk_dict(doc))
    return results


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    fused_scores: dict[str, float] = {}
    items_by_id: dict[str, dict[str, Any]] = {}

    for result_list in ranked_lists:
        for rank, item in enumerate(result_list, start=1):
            chunk_id = str(item["chunk_id"])
            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0.0
                items_by_id[chunk_id] = dict(item)
            fused_scores[chunk_id] += 1.0 / (k + rank)

    ranked_ids: list[tuple[float, str]] = []
    for chunk_id, score in fused_scores.items():
        ranked_ids.append((score, chunk_id))

    def _by_fused_score(pair: tuple[float, str]) -> float:
        return pair[0]

    ranked_ids.sort(key=_by_fused_score, reverse=True)

    fused_results: list[dict[str, Any]] = []
    for score, chunk_id in ranked_ids[:top_k]:
        merged = dict(items_by_id[chunk_id])
        merged["rrf_score"] = score
        fused_results.append(merged)
    return fused_results
