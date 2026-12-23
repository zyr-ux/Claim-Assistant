from pathlib import Path
from typing import Any

import pytest

from claim_assistant.config.database import (
    chroma_write_lock,
    get_chroma_client,
    get_chroma_collection,
    reset_chroma_client,
)
from claim_assistant.ingestion.indexer import index_documents, reindex_document
from claim_assistant.schemas.documents import DocumentChunk


class _StubEmbeddings:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding API unavailable")
        vectors: list[list[float]] = []
        for index, _text in enumerate(texts):
            vectors.append([float(index + 1), 0.5, 0.25])
        return vectors


def _make_chunk(doc_id: str, chunk_index: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{doc_id}-chunk-{chunk_index}",
        document_id=doc_id,
        text=text,
        metadata={
            "document_id": doc_id,
            "source_type": "policy",
            "title": "Test Policy",
            "version": "1.0",
            "department": "motor_claims",
            "access_level": "shared",
            "chunk_index": chunk_index,
        },
    )


def test_get_chroma_client_reuses_instance_and_resets(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_cache"
    client_one = get_chroma_client(persist_dir=chroma_dir)
    client_two = get_chroma_client(persist_dir=chroma_dir)
    assert client_one is client_two

    reset_chroma_client(persist_dir=chroma_dir)
    client_three = get_chroma_client(persist_dir=chroma_dir)
    assert client_three is not client_one


def test_index_documents_reset_removes_stale_chunks_and_deduplicates(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_reset"
    collection_name = "test_reset_collection"
    embedder = _StubEmbeddings()

    initial_chunks = [
        _make_chunk("DOC-1", 0, "First chunk"),
        _make_chunk("DOC-1", 1, "Second chunk that will be removed"),
        _make_chunk("DOC-1", 1, "Duplicate chunk id should deduplicate cleanly"),
    ]
    count_one = index_documents(
        chunks=initial_chunks,
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=embedder,
        reset=True,
    )
    assert count_one == 2

    updated_chunks = [
        _make_chunk("DOC-1", 0, "Updated first chunk only"),
    ]
    count_two = index_documents(
        chunks=updated_chunks,
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=embedder,
        reset=True,
    )
    assert count_two == 1

    collection = get_chroma_collection(collection_name=collection_name, persist_dir=chroma_dir)
    assert collection.count() == 1
    stored: dict[str, Any] = collection.get(include=["documents"])
    assert stored["ids"] == ["DOC-1-chunk-0"]
    assert stored["documents"] == ["Updated first chunk only"]


def test_index_documents_preserves_existing_collection_on_embedding_failure(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_fail"
    collection_name = "test_preserve_on_fail"

    initial_chunks = [_make_chunk("DOC-2", 0, "Existing healthy chunk")]
    index_documents(
        chunks=initial_chunks,
        collection_name=collection_name,
        persist_dir=chroma_dir,
        embeddings_client=_StubEmbeddings(fail=False),
        reset=True,
    )

    with pytest.raises(RuntimeError, match="embedding API unavailable"):
        index_documents(
            chunks=[_make_chunk("DOC-2", 0, "New chunk")],
            collection_name=collection_name,
            persist_dir=chroma_dir,
            embeddings_client=_StubEmbeddings(fail=True),
            reset=True,
        )

    collection = get_chroma_collection(collection_name=collection_name, persist_dir=chroma_dir)
    assert collection.count() == 1


def test_document_reindex_preserves_chunks_on_failure_and_removes_stale_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "chroma"
    original = [_make_chunk("DOC-1", 0, "Original"), _make_chunk("DOC-1", 1, "Stale")]
    other = _make_chunk("DOC-2", 0, "Unrelated")
    replacement = [_make_chunk("DOC-1", 0, "Replacement")]
    index_documents([*original, other], persist_dir=directory, embeddings_client=_StubEmbeddings())
    collection = get_chroma_collection(persist_dir=directory)

    with pytest.raises(RuntimeError, match="embedding API unavailable"):
        reindex_document("DOC-1", replacement, persist_dir=directory, embeddings_client=_StubEmbeddings(fail=True))
    assert set(collection.get(include=["documents"])["documents"]) == {"Original", "Stale", "Unrelated"}

    assert reindex_document("DOC-1", [], persist_dir=directory) == 0
    assert collection.count() == 3
    with monkeypatch.context() as context:
        def fail_delete(**_: Any) -> None:
            raise RuntimeError("simulated Chroma write failure")

        def return_collection(**_: Any) -> Any:
            return collection

        context.setattr(collection, "delete", fail_delete)
        context.setattr("claim_assistant.ingestion.indexer.get_chroma_collection", return_collection)
        with pytest.raises(RuntimeError, match="simulated Chroma write failure"):
            reindex_document("DOC-1", replacement, persist_dir=directory, embeddings_client=_StubEmbeddings())
        assert set(collection.get(include=["documents"])["documents"]) == {"Original", "Stale", "Unrelated"}

    assert reindex_document("DOC-1", replacement, persist_dir=directory, embeddings_client=_StubEmbeddings()) == 1
    assert set(collection.get(include=["documents"])["documents"]) == {"Replacement", "Unrelated"}


def test_chroma_write_lock_creates_sibling_lock_and_allows_reentry_after_exit(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_lock_dir"
    with chroma_write_lock(persist_dir=chroma_dir):
        assert (tmp_path / ".chroma_lock_dir.lock").exists()

    with chroma_write_lock(persist_dir=chroma_dir):
        assert chroma_dir.exists()
