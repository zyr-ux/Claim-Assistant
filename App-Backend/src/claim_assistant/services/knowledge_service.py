from collections.abc import Iterator
from pathlib import Path
from typing import Any

from claim_assistant.agents.orchestrator_agent.orchestrator_graph import run_orchestrator, stream_orchestrator
from claim_assistant.config.logging_config import get_logger
from claim_assistant.config.settings import CHROMA_COLLECTION_NAME
from claim_assistant.ingestion.chunking import chunk_documents
from claim_assistant.ingestion.indexer import index_documents, reindex_document
from claim_assistant.ingestion.loaders import load_documents
from claim_assistant.ingestion.metadata import validate_metadata
from claim_assistant.ingestion.normalizer import normalise_documents
from claim_assistant.rag.chain import answer_knowledge_query

logger = get_logger(__name__)


def ingest_knowledge_corpus(
    data_dir: Path | None = None,
    metadata_path: Path | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    cleaned_doc_id: str | None = None
    if document_id is not None:
        stripped = document_id.strip()
        if not stripped:
            return {
                "ok": False,
                "error_code": "INVALID_INPUT",
                "message": "document_id must be non-empty when provided",
            }
        cleaned_doc_id = stripped

    raw_docs, report = load_documents(data_dir=data_dir, metadata_path=metadata_path)
    normalised = normalise_documents(raw_docs)
    valid_docs, metadata_errors = validate_metadata(normalised)
    chunks = chunk_documents(valid_docs)

    if cleaned_doc_id is not None:
        indexed_count = reindex_document(
            document_id=cleaned_doc_id,
            chunks=chunks,
            collection_name=collection_name,
            persist_dir=persist_dir,
            embeddings_client=embeddings_client,
        )
        if indexed_count == 0:
            return {
                "ok": False,
                "error_code": "DOCUMENT_NOT_INDEXABLE",
                "message": "No valid replacement chunks were found for this document.",
            }
    else:
        indexed_count = index_documents(
            chunks=chunks,
            collection_name=collection_name,
            persist_dir=persist_dir,
            embeddings_client=embeddings_client,
        )

    return {
        "ok": True,
        "indexed_chunks": indexed_count,
        "valid_documents": len(valid_docs),
        "metadata_errors": metadata_errors,
        "report": report.model_dump(),
    }


def query_knowledge_base(
    question: str,
    role: str = "claims_officer",
    top_k: int = 5,
    source_types: list[str] | None = None,
    session_id: str | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
    llm_client: Any = None,
    corpus_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not question.strip():
        return {"ok": False, "error_code": "INVALID_INPUT", "message": "question must be non-empty"}

    if (
        collection_name != CHROMA_COLLECTION_NAME
        or persist_dir is not None
        or embeddings_client is not None
        or llm_client is not None
        or corpus_chunks is not None
    ):
        result = answer_knowledge_query(
            question=question.strip(),
            role=role,
            top_k=top_k,
            source_types=source_types,
            session_id=session_id,
            collection_name=collection_name,
            persist_dir=persist_dir,
            embeddings_client=embeddings_client,
            llm_client=llm_client,
            corpus_chunks=corpus_chunks,
        )
        result["ok"] = True
        return result

    orch_output = run_orchestrator(
        prompt=question.strip(),
        role=role,
        session_id=session_id,
        thread_id=session_id or "default",
        top_k=top_k,
        source_types=source_types,
        allow_assessment=False,
    )
    payload = dict(orch_output.get("result", {}))
    payload["route"] = orch_output.get("route", "")
    payload["ok"] = True
    return payload


def stream_knowledge_base(
    question: str,
    role: str = "claims_officer",
    top_k: int = 5,
    source_types: list[str] | None = None,
    session_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    cleaned_question = question.strip()
    if not cleaned_question:
        yield {"event": "failed", "error_code": "INVALID_INPUT", "error": "question must be non-empty"}
        return

    try:
        yield from stream_orchestrator(
            prompt=cleaned_question,
            role=role,
            session_id=session_id,
            thread_id=session_id or "default",
            top_k=top_k,
            source_types=source_types,
            allow_assessment=False,
        )
    except Exception as exc:
        logger.warning("knowledge_stream_failed error=%s", type(exc).__name__)
        yield {"event": "failed", "error_code": "QUERY_ERROR", "error": "The knowledge query could not be completed."}
