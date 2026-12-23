from pathlib import Path
from typing import Any

from langchain_core.retrievers import BaseRetriever

from claim_assistant.cache.retrieval_cache import (
    CorpusKey,
    get_cache_generation,
    get_cached_corpus,
    get_cached_lexical,
    get_cached_retrieval,
    set_cached_corpus,
    set_cached_lexical,
    set_cached_retrieval,
)
from claim_assistant.config.database import get_chroma_collection
from claim_assistant.config.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR
from claim_assistant.retrieval.dense import build_dense_retriever
from claim_assistant.retrieval.fusion import ensemble_retrieve
from claim_assistant.retrieval.lexical import build_lexical_retriever


def _load_corpus_from_chroma(
    cache_key: CorpusKey,
    generation: int,
) -> list[dict[str, Any]]:
    cached = get_cached_corpus(cache_key)
    if cached is not None:
        return cached

    directory, collection_name = cache_key
    collection = get_chroma_collection(collection_name=collection_name, persist_dir=Path(directory))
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
    set_cached_corpus(cache_key, items, generation)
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
    target_dir = (persist_dir or CHROMA_DIR).resolve()
    source_tuple = tuple(sorted(source_types or []))
    generation = get_cache_generation()
    retrieval_key = (
        query.strip().lower(),
        role,
        top_k,
        source_tuple,
        collection_name,
        str(target_dir),
    )
    cache_results = corpus_chunks is None and embeddings_client is None
    if cache_results:
        cached_results = get_cached_retrieval(retrieval_key)
        if cached_results is not None:
            return cached_results

    retrievers: list[BaseRetriever] = []
    dense_retriever = build_dense_retriever(
        role=role,
        top_k=8,
        source_types=source_types,
        collection_name=collection_name,
        persist_dir=target_dir,
        embeddings_client=embeddings_client,
    )
    if dense_retriever is not None:
        retrievers.append(dense_retriever)

    corpus_key = (str(target_dir), collection_name)
    lexical_key = (corpus_key, role, source_tuple)
    lexical_retriever = get_cached_lexical(lexical_key) if corpus_chunks is None else None
    if lexical_retriever is None:
        chunks = corpus_chunks
        if chunks is None:
            chunks = _load_corpus_from_chroma(corpus_key, generation)
        lexical_retriever = build_lexical_retriever(
            corpus_chunks=chunks,
            role=role,
            top_k=8,
            source_types=source_types,
        )
        if corpus_chunks is None and lexical_retriever is not None:
            set_cached_lexical(lexical_key, lexical_retriever, generation)
    if lexical_retriever is not None:
        retrievers.append(lexical_retriever)

    fused = ensemble_retrieve(
        retrievers=retrievers,
        query=query,
        top_k=top_k,
        c=60,
    )
    if cache_results:
        set_cached_retrieval(retrieval_key, fused, generation)
    return fused
