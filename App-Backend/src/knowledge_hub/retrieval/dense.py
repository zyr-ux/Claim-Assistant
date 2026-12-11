from pathlib import Path
from typing import Any

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from knowledge_hub.config.database import get_chroma_collection
from knowledge_hub.config.settings import CHROMA_COLLECTION_NAME, GEMINI_EMBEDDING_MODEL
from knowledge_hub.retrieval.filters import build_chroma_where_filter


def dense_search(
    query: str,
    role: str,
    top_k: int = 8,
    source_types: list[str] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
) -> list[dict[str, Any]]:
    where_filter = build_chroma_where_filter(role=role, source_types=source_types)
    if where_filter is None:
        return []

    embedder = embeddings_client
    if embedder is None:
        embedder = GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)

    query_vector = embedder.embed_query(query)
    collection = get_chroma_collection(collection_name=collection_name, persist_dir=persist_dir)
    raw = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    ids_list = raw.get("ids", [[]])[0]
    docs_list = raw.get("documents", [[]])[0]
    metas_list = raw.get("metadatas", [[]])[0]
    distances_list = raw.get("distances", [[]])[0]

    results: list[dict[str, Any]] = []
    for index, chunk_id in enumerate(ids_list):
        distance = float(distances_list[index])
        results.append(
            {
                "chunk_id": chunk_id,
                "text": docs_list[index],
                "metadata": metas_list[index],
                "score": 1.0 / (1.0 + distance),
            }
        )
    return results
