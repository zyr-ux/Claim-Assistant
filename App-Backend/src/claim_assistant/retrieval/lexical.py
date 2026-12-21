from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from claim_assistant.retrieval.dense import _document_to_chunk_dict
from claim_assistant.retrieval.filters import filter_chunks_by_role_and_source


def build_lexical_retriever(
    corpus_chunks: list[dict[str, Any]],
    role: str,
    top_k: int = 8,
    source_types: list[str] | None = None,
) -> BM25Retriever | None:
    allowed_chunks = filter_chunks_by_role_and_source(
        items=corpus_chunks,
        role=role,
        source_types=source_types,
    )
    if not allowed_chunks:
        return None

    documents: list[Document] = []
    for chunk in allowed_chunks:
        metadata = dict(chunk.get("metadata", {}))
        chunk_id = str(chunk.get("chunk_id", ""))
        if chunk_id and "chunk_id" not in metadata:
            metadata["chunk_id"] = chunk_id
        documents.append(
            Document(
                id=chunk_id,
                page_content=str(chunk.get("text", "")),
                metadata=metadata,
            )
        )

    return BM25Retriever.from_documents(documents, k=top_k)


def lexical_search(
    query: str,
    corpus_chunks: list[dict[str, Any]],
    role: str,
    top_k: int = 8,
    source_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    retriever = build_lexical_retriever(
        corpus_chunks=corpus_chunks,
        role=role,
        top_k=top_k,
        source_types=source_types,
    )
    if retriever is None:
        return []

    docs = retriever.invoke(query)
    results: list[dict[str, Any]] = []
    for doc in docs:
        results.append(_document_to_chunk_dict(doc))
    return results
