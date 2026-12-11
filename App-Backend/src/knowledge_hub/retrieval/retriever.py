from pathlib import Path
from typing import Any

from knowledge_hub.cache.retrieval_cache import (
    get_cached_corpus,
    get_cached_retrieval,
    set_cached_corpus,
    set_cached_retrieval,
)
from knowledge_hub.config.database import get_chroma_collection
from knowledge_hub.config.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR
from knowledge_hub.retrieval.dense import dense_search
from knowledge_hub.retrieval.fusion import reciprocal_rank_fusion
from knowledge_hub.retrieval.lexical import lexical_search


def _load_corpus_from_chroma(
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
) -> list[dict[str, Any]]:
    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR
    cache_key = (str(target_dir), collection_name)
    cached = get_cached_corpus(cache_key)
    if cached is not None:
        return cached

    collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)
    raw = collection.get(include=["documents", "metadatas"])
    ids = raw.get("ids", [])
    docs = raw.get("documents", [])
    metas = raw.get("metadatas", [])

    items: list[dict[str, Any]] = []
    for index, chunk_id in enumerate(ids):
        items.append(
            {
                "chunk_id": chunk_id,
                "text": docs[index],
                "metadata": metas[index],
            }
        )
    set_cached_corpus(cache_key, items)
    return items


def hybrid_retrieve(
    query: str,
    role: str = "claims_officer",
    top_k: int = 5,
    source_types: list[str] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
    corpus_chunks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR
    source_tuple: tuple[str, ...] = ()
    if source_types:
        source_tuple = tuple(sorted(source_types))
    retrieval_key = (
        query.strip().lower(),
        role,
        top_k,
        source_tuple,
        collection_name,
        str(target_dir),
    )
    if corpus_chunks is None:
        cached_results = get_cached_retrieval(retrieval_key)
        if cached_results is not None:
            return cached_results

    dense_results = dense_search(
        query=query,
        role=role,
        top_k=8,
        source_types=source_types,
        collection_name=collection_name,
        persist_dir=persist_dir,
        embeddings_client=embeddings_client,
    )

    chunks = corpus_chunks
    if chunks is None:
        chunks = _load_corpus_from_chroma(
            collection_name=collection_name,
            persist_dir=persist_dir,
        )

    lexical_results = lexical_search(
        query=query,
        corpus_chunks=chunks,
        role=role,
        top_k=8,
        source_types=source_types,
    )

    fused = reciprocal_rank_fusion(
        ranked_lists=[dense_results, lexical_results],
        k=60,
        top_k=top_k,
    )
    if corpus_chunks is None:
        set_cached_retrieval(retrieval_key, fused)
    return fused
