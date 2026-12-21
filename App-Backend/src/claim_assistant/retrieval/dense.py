from pathlib import Path
from typing import Any

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from claim_assistant.config.database import get_chroma_client
from claim_assistant.config.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR, GEMINI_EMBEDDING_MODEL
from claim_assistant.retrieval.filters import build_chroma_where_filter


def _document_to_chunk_dict(doc: Document, score: float | None = None) -> dict[str, Any]:
    metadata = dict(doc.metadata)
    chunk_id = doc.id
    if not chunk_id:
        chunk_id = str(metadata.get("chunk_id", ""))
    if not chunk_id:
        document_id = str(metadata.get("document_id", ""))
        chunk_index = metadata.get("chunk_index", 0)
        chunk_id = f"{document_id}-chunk-{chunk_index}"

    item: dict[str, Any] = {
        "chunk_id": chunk_id,
        "text": doc.page_content,
        "metadata": metadata,
    }
    if score is not None:
        item["score"] = score
    return item


def build_dense_retriever(
    role: str,
    top_k: int = 8,
    source_types: list[str] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
) -> VectorStoreRetriever | None:
    where_filter = build_chroma_where_filter(role=role, source_types=source_types)
    if where_filter is None:
        return None

    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    embedder = embeddings_client
    if embedder is None:
        embedder = GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)

    client = get_chroma_client(persist_dir=target_dir)
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embedder,
    )
    return vectorstore.as_retriever(
        search_kwargs={
            "k": top_k,
            "filter": where_filter,
        }
    )


def dense_search(
    query: str,
    role: str,
    top_k: int = 8,
    source_types: list[str] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
) -> list[dict[str, Any]]:
    retriever = build_dense_retriever(
        role=role,
        top_k=top_k,
        source_types=source_types,
        collection_name=collection_name,
        persist_dir=persist_dir,
        embeddings_client=embeddings_client,
    )
    if retriever is None:
        return []

    docs = retriever.invoke(query)
    results: list[dict[str, Any]] = []
    for doc in docs:
        results.append(_document_to_chunk_dict(doc))
    return results
