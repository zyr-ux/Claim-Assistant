import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from claim_assistant.config.logging_config import get_logger
from claim_assistant.rag.citations import extract_citations

logger = get_logger(__name__)

TRANSIENT_EXCEPTIONS = (TimeoutError, FuturesTimeoutError, ConnectionError, OSError)


def call_with_reliability(
    func: Callable[..., Any],
    *args: Any,
    timeout_seconds: float = 15.0,
    max_retries: int = 2,
    backoff_seconds: float = 0.2,
    **kwargs: Any,
) -> Any:
    bounded_retries = min(max_retries, 2)
    attempt = 0

    while attempt <= bounded_retries:
        start = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(func, *args, **kwargs)
                result = future.result(timeout=timeout_seconds)
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info("call=%s status=ok attempt=%s duration_ms=%s", func.__name__, attempt + 1, duration_ms)
            return result
        except TRANSIENT_EXCEPTIONS as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.warning(
                "call=%s status=transient_error attempt=%s duration_ms=%s error=%s",
                func.__name__,
                attempt + 1,
                duration_ms,
                type(exc).__name__,
            )
            if attempt >= bounded_retries:
                raise
            time.sleep(backoff_seconds * (attempt + 1))
            attempt += 1


def citation_only_fallback(question: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    if not chunks:
        return {
            "question": question,
            "answer": "Insufficient evidence in the supplied documents to answer this question.",
            "citations": [],
            "fallback_used": True,
        }

    citations = extract_citations(chunks)
    citation_dicts: list[dict[str, Any]] = []
    doc_ids: list[str] = []
    for citation in citations:
        citation_dicts.append(citation.model_dump())
        if citation.document_id not in doc_ids:
            doc_ids.append(citation.document_id)

    return {
        "question": question,
        "answer": f"LLM unavailable. Relevant supporting sources: {', '.join(doc_ids)}.",
        "citations": citation_dicts,
        "fallback_used": True,
    }
