import time
from pathlib import Path
from typing import Any

from claim_assistant.config.logging_config import get_logger
from claim_assistant.config.settings import CHROMA_COLLECTION_NAME
from claim_assistant.retrieval.retriever import hybrid_retrieve
from claim_assistant.schemas.tools import KnowledgeSearchRequest

logger = get_logger(__name__)


def search_knowledge(
    query: str,
    role: str = "claims_officer",
    top_k: int = 5,
    source_types: list[str] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
    corpus_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        req = KnowledgeSearchRequest(
            query=query.strip(),
            role=role,
            top_k=top_k,
            source_types=source_types,
        )
    except Exception:
        logger.info("tool=search_knowledge status=error error_code=INVALID_INPUT")
        return {"ok": False, "error_code": "INVALID_INPUT", "message": "Invalid knowledge search request"}

    results = hybrid_retrieve(
        query=req.query,
        role=req.role,
        top_k=req.top_k,
        source_types=req.source_types,
        collection_name=collection_name,
        persist_dir=persist_dir,
        embeddings_client=embeddings_client,
        corpus_chunks=corpus_chunks,
    )
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "tool=search_knowledge role=%s count=%s status=ok duration_ms=%s",
        req.role,
        len(results),
        duration_ms,
    )
    return {
        "ok": True,
        "query": req.query,
        "role": req.role,
        "results": results,
    }
