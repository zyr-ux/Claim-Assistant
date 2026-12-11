from pathlib import Path
from typing import Any

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from knowledge_hub.cache.retrieval_cache import clear_retrieval_cache
from knowledge_hub.config.database import get_chroma_collection
from knowledge_hub.config.settings import CHROMA_COLLECTION_NAME, GEMINI_EMBEDDING_MODEL
from knowledge_hub.schemas.documents import DocumentChunk


def index_documents(
    chunks: list[DocumentChunk],
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
) -> int:
    if not chunks:
        return 0

    embedder = embeddings_client
    if embedder is None:
        embedder = GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)

    collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)

    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    for chunk in chunks:
        ids.append(chunk.chunk_id)
        texts.append(chunk.text)
        metadatas.append(chunk.metadata)

    vectors = embedder.embed_documents(texts)
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=vectors)
    clear_retrieval_cache()
    return len(ids)


def reindex_document(
    document_id: str,
    chunks: list[DocumentChunk],
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
) -> int:
    collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)
    collection.delete(where={"document_id": document_id})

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
