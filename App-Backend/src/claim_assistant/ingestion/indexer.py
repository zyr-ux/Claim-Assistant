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


def _prepare_chunks(chunks: list[DocumentChunk], embeddings_client: Any) -> dict[str, Any]:
    unique_chunks = _deduplicate_chunks(chunks)
    texts: list[str] = []
    ids: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for chunk in unique_chunks:
        texts.append(chunk.text)
        ids.append(chunk.chunk_id)
        metadatas.append(chunk.metadata)
    if embeddings_client is not None:
        embedder = embeddings_client
    else:
        embedder = build_embeddings()
    vectors = _embed_in_batches(embedder, texts)
    if len(vectors) != len(unique_chunks):
        raise ValueError("Embedding count does not match chunk count")
    return {
        "ids": ids,
        "documents": texts,
        "metadatas": metadatas,
        "embeddings": vectors,
    }


def _upsert_batches(collection: Any, rows: dict[str, Any]) -> None:
    for start in range(0, len(rows["ids"]), _DEFAULT_BATCH_SIZE):
        end = start + _DEFAULT_BATCH_SIZE
        batch_rows: dict[str, Any] = {}
        for column, values in rows.items():
            batch_rows[column] = values[start:end]
        collection.upsert(**batch_rows)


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

    rows = _prepare_chunks(chunks, embeddings_client)

    with chroma_write_lock(persist_dir=persist_dir):
        try:
            if reset:
                collection = _reset_collection(collection_name=collection_name, persist_dir=persist_dir)
            else:
                collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)

            _upsert_batches(collection, rows)
        finally:
            clear_retrieval_cache()
    return len(rows["ids"])


def reindex_document(
    document_id: str,
    chunks: list[DocumentChunk],
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
) -> int:
    doc_chunks: list[DocumentChunk] = []
    for chunk in chunks:
        if chunk.document_id == document_id:
            doc_chunks.append(chunk)
    if not doc_chunks:
        return 0

    rows = _prepare_chunks(doc_chunks, embeddings_client)
    with chroma_write_lock(persist_dir=persist_dir):
        collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)
        original = collection.get(where={"document_id": document_id}, include=["documents", "metadatas", "embeddings"])
        original_ids = set(original["ids"])
        replacement_ids = set(rows["ids"])
        stale_ids = sorted(original_ids - replacement_ids)
        try:
            _upsert_batches(collection, rows)
            if stale_ids:
                collection.delete(ids=stale_ids)
        except Exception:
            if original_ids:
                old_rows: dict[str, Any] = {}
                for column in rows:
                    old_rows[column] = original[column]
                _upsert_batches(collection, old_rows)
            new_ids = sorted(replacement_ids - original_ids)
            if new_ids:
                collection.delete(ids=new_ids)
            raise
        finally:
            clear_retrieval_cache()
    return len(rows["ids"])
