from typing import Any

from rank_bm25 import BM25Okapi

from knowledge_hub.retrieval.filters import filter_chunks_by_role_and_source


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def lexical_search(
    query: str,
    corpus_chunks: list[dict[str, Any]],
    role: str,
    top_k: int = 8,
    source_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    allowed_chunks = filter_chunks_by_role_and_source(
        items=corpus_chunks,
        role=role,
        source_types=source_types,
    )
    if not allowed_chunks:
        return []

    tokenized_corpus: list[list[str]] = []
    for chunk in allowed_chunks:
        tokenized_corpus.append(_tokenize(str(chunk.get("text", ""))))

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query))

    scored_items: list[tuple[float, int]] = []
    for index, score in enumerate(scores):
        scored_items.append((float(score), index))

    def _by_score(pair: tuple[float, int]) -> float:
        return pair[0]

    scored_items.sort(key=_by_score, reverse=True)

    results: list[dict[str, Any]] = []
    for score, index in scored_items[:top_k]:
        if score <= 0.0:
            continue
        item = dict(allowed_chunks[index])
        item["score"] = score
        results.append(item)
    return results
