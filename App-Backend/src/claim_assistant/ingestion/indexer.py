import shutil
from pathlib import Path
from typing import Any

from claim_assistant.cache.retrieval_cache import clear_retrieval_cache
from claim_assistant.config.database import (
    chroma_write_lock,
    get_chroma_client,
    get_chroma_collection,
    reset_chroma_client,
)
from claim_assistant.config.genai import build_embeddings
from claim_assistant.config.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR
from claim_assistant.schemas.documents import DocumentChunk

_DEFAULT_BATCH_SIZE = 100


def _deduplicate_chunks(chunks: list[DocumentChunk]) -> list[DocumentChunk]:
    by_id: dict[str, DocumentChunk] = {}
    for chunk in chunks:
        by_id[chunk.chunk_id] = chunk
    return list(by_id.values())


def _embed_in_batches(embedder: Any, texts: list[str], batch_size: int = _DEFAULT_BATCH_SIZE) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors.extend(embedder.embed_documents(batch))
    return vectors


def _reset_collection(collection_name: str, persist_dir: Path | None) -> Any:
    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR

    try:
        client = get_chroma_client(persist_dir=target_dir)
        existing = client.list_collections()
        for col in existing:
            col_name = getattr(col, "name", col)
            if col_name == collection_name:
                client.delete_collection(name=collection_name)
                break
        return client.get_or_create_collection(name=collection_name)
    except Exception:
        # Rebuild the local Chroma directory if its SQLite or HNSW files are corrupted.
        reset_chroma_client(persist_dir=target_dir)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        client = get_chroma_client(persist_dir=target_dir)
        return client.get_or_create_collection(name=collection_name)


def index_documents(
    chunks: list[DocumentChunk],
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
    reset: bool = False,
) -> int:
    if not chunks:
        return 0

    unique_chunks = _deduplicate_chunks(chunks)

    embedder = embeddings_client
    if embedder is None:
        embedder = build_embeddings()

    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    for chunk in unique_chunks:
        ids.append(chunk.chunk_id)
        texts.append(chunk.text)
        metadatas.append(chunk.metadata)

    # Compute embeddings before mutating Chroma so API failures leave the index intact.
    vectors = _embed_in_batches(embedder, texts)

    with chroma_write_lock(persist_dir=persist_dir):
        try:
            if reset:
                collection = _reset_collection(collection_name=collection_name, persist_dir=persist_dir)
            else:
                collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)

            for start in range(0, len(ids), _DEFAULT_BATCH_SIZE):
                end = start + _DEFAULT_BATCH_SIZE
                collection.upsert(
                    ids=ids[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                    embeddings=vectors[start:end],
                )
        finally:
            clear_retrieval_cache()
    return len(ids)


def reindex_document(
    document_id: str,
    chunks: list[DocumentChunk],
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
) -> int:
    with chroma_write_lock(persist_dir=persist_dir):
        collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)
        try:
            collection.delete(where={"document_id": document_id})
        finally:
            clear_retrieval_cache()

    doc_chunks: list[DocumentChunk] = []
    for chunk in chunks:
        if chunk.document_id == document_id:
            doc_chunks.append(chunk)

    return index_documents(
        chunks=doc_chunks,
        collection_name=collection_name,
        persist_dir=persist_dir,
        embeddings_client=embeddings_client,
    )
