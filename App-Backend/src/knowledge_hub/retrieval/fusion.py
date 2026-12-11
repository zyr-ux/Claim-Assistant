from typing import Any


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
