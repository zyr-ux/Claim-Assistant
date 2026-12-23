import json
import threading
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import httpx

from claim_assistant_web.config import API_BASE_URL

_DEFAULT_HTTPX_CLIENT = httpx.Client
_CLIENT_LOCK = threading.Lock()
_SHARED_CLIENTS: dict[tuple[str, float], httpx.Client] = {}


def _get_client(base_url: str, timeout: float) -> httpx.Client:
    if httpx.Client is not _DEFAULT_HTTPX_CLIENT:
        return httpx.Client(base_url=base_url, timeout=timeout)
    cache_key = (base_url, timeout)
    with _CLIENT_LOCK:
        client = _SHARED_CLIENTS.get(cache_key)
        if client is None or client.is_closed:
            client = httpx.Client(base_url=base_url, timeout=timeout)
            _SHARED_CLIENTS[cache_key] = client
        return client


def _build_headers(role: str, session_id: str | None = None) -> dict[str, str]:
    headers = {"X-User-Role": role}
    if session_id is not None and session_id.strip():
        headers["X-Session-Id"] = session_id.strip()
    return headers


def _parse_response(response: httpx.Response) -> dict[str, Any]:
    correlation_id = response.headers.get("X-Correlation-Id", "")
    try:
        data = response.json()
    except ValueError:
        data = {"message": response.text}

    if response.status_code >= 400:
        error_code = str(data.get("error_code", f"HTTP_{response.status_code}"))
        message = str(data.get("message", data.get("detail", "Request failed")))
        return {
            "ok": False,
            "status_code": response.status_code,
            "error_code": error_code,
            "message": message,
            "correlation_id": correlation_id,
        }

    if isinstance(data, dict):
        result: dict[str, Any] = dict(data)
        result["ok"] = True
        result["correlation_id"] = correlation_id
        return result

    return {"ok": True, "data": data, "correlation_id": correlation_id}


def _request(
    method: str,
    path: str,
    base_url: str,
    timeout: float,
    headers: dict[str, str] | None = None,
    json_payload: dict[str, Any] | None = None,
    params: dict[str, str] | None = None,
    connection_error_message: str | None = None,
) -> dict[str, Any]:
    try:
        client = _get_client(base_url, timeout)
        response = client.request(
            method,
            path,
            headers=headers,
            json=json_payload,
            params=params,
        )
        return _parse_response(response)
    except httpx.HTTPError as exc:
        message = str(exc)
        if connection_error_message is not None:
            message = f"{connection_error_message}: {type(exc).__name__}"
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": message}


def check_health(base_url: str = API_BASE_URL, timeout: float = 5.0) -> dict[str, Any]:
    return _request(
        "GET",
        "/health",
        base_url=base_url,
        timeout=timeout,
        connection_error_message=f"Cannot reach backend at {base_url}",
    )


def ingest_documents(
    role: str,
    document_id: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 120.0,
) -> dict[str, Any]:
    payload: dict[str, Any] | None = None
    if document_id is not None and document_id.strip():
        payload = {"document_id": document_id.strip()}

    return _request(
        "POST",
        "/documents/ingest",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        json_payload=payload,
    )


def list_claims(role: str, base_url: str = API_BASE_URL, timeout: float = 15.0) -> dict[str, Any]:
    return _request("GET", "/claims", base_url=base_url, timeout=timeout, headers=_build_headers(role))


def get_claim(claim_id: str, role: str, base_url: str = API_BASE_URL, timeout: float = 15.0) -> dict[str, Any]:
    safe_claim_id = quote(claim_id, safe="")
    return _request(
        "GET",
        f"/claims/{safe_claim_id}",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
    )


def _stream_ndjson_post(
    path: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    default_error_message: str,
    base_url: str,
    timeout: float,
) -> Iterator[dict[str, Any]]:
    try:
        client = _get_client(base_url, timeout)
        with client.stream("POST", path, json=payload, headers=headers) as response:
            correlation_id = response.headers.get("X-Correlation-Id", "")
            if response.status_code >= 400:
                raw = response.read().decode("utf-8", errors="replace")
                try:
                    err = json.loads(raw)
                except ValueError:
                    err = {"error_code": f"HTTP_{response.status_code}", "message": raw}
                yield {
                    "event": "failed",
                    "error_code": err.get("error_code", f"HTTP_{response.status_code}"),
                    "error": err.get("message", default_error_message),
                    "correlation_id": correlation_id,
                }
                return

            for line in response.iter_lines():
                cleaned = line.strip()
                if not cleaned:
                    continue
                try:
                    event = json.loads(cleaned)
                except ValueError as exc:
                    yield {
                        "event": "failed",
                        "error_code": "INVALID_STREAM_PAYLOAD",
                        "error": f"Malformed stream event: {exc}",
                        "correlation_id": correlation_id,
                    }
                    return
                event["correlation_id"] = correlation_id
                yield event
    except httpx.HTTPError as exc:
        yield {"event": "failed", "error_code": "CONNECTION_ERROR", "error": str(exc)}


def stream_knowledge_query(
    question: str,
    role: str,
    session_id: str | None = None,
    source_types: list[str] | None = None,
    top_k: int = 5,
    base_url: str = API_BASE_URL,
    timeout: float = 90.0,
) -> Iterator[dict[str, Any]]:
    payload: dict[str, Any] = {
        "question": question,
        "top_k": top_k,
    }
    if source_types:
        payload["source_types"] = source_types
    if session_id is not None and session_id.strip():
        payload["session_id"] = session_id.strip()

    yield from _stream_ndjson_post(
        path="/knowledge/query",
        payload=payload,
        headers=_build_headers(role, session_id=session_id),
        default_error_message="Query failed",
        base_url=base_url,
        timeout=timeout,
    )


def stream_preliminary_assessment(
    claim_id: str,
    thread_id: str,
    role: str,
    max_steps: int = 10,
    base_url: str = API_BASE_URL,
    timeout: float = 120.0,
) -> Iterator[dict[str, Any]]:
    safe_claim_id = quote(claim_id, safe="")
    payload = {
        "thread_id": thread_id,
        "max_steps": max_steps,
        "stream": True,
    }
    yield from _stream_ndjson_post(
        path=f"/claims/{safe_claim_id}/preliminary-assessment",
        payload=payload,
        headers=_build_headers(role),
        default_error_message="Assessment failed",
        base_url=base_url,
        timeout=timeout,
    )


def submit_claim_for_review(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    role: str,
    base_url: str = API_BASE_URL,
    timeout: float = 30.0,
    *,
    assessment_id: str | None = None,
) -> dict[str, Any]:
    safe_claim_id = quote(claim_id, safe="")
    payload = {
        "thread_id": thread_id,
        "ai_recommendation": ai_recommendation,
        "summary": summary,
        "idempotency_key": idempotency_key,
    }
    if assessment_id is not None:
        payload["assessment_id"] = assessment_id
    return _request(
        "POST",
        f"/claims/{safe_claim_id}/submit-for-review",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        json_payload=payload,
    )


def list_reviews(
    role: str,
    status: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    params: dict[str, str] = {}
    if status is not None and status.strip():
        params["status"] = status.strip()
    return _request(
        "GET",
        "/reviews",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        params=params,
    )


def submit_review_decision(
    review_id: str,
    decision: str,
    reviewer_id: str,
    role: str,
    reason: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 60.0,
) -> dict[str, Any]:
    safe_review_id = quote(review_id, safe="")
    payload: dict[str, Any] = {
        "decision": decision,
        "reviewer_id": reviewer_id,
        "reason": reason,
    }
    return _request(
        "POST",
        f"/reviews/{safe_review_id}/decision",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        json_payload=payload,
    )


def get_case_audit(
    case_id: str,
    role: str,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    safe_case_id = quote(case_id, safe="")
    return _request(
        "GET",
        f"/cases/{safe_case_id}/audit",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
    )


def get_evaluation_scorecard(
    role: str,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    return _request(
        "GET",
        "/evaluation/scorecard",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
    )


def run_evaluation(
    role: str,
    top_k: int = 5,
    base_url: str = API_BASE_URL,
    timeout: float = 1200.0,
) -> dict[str, Any]:
    return _request(
        "POST",
        "/evaluation/run",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        params={"top_k": str(top_k)},
    )


def list_threads(
    role: str = "claims_officer",
    limit: int = 30,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    return _request(
        "GET",
        "/threads",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        params={"limit": str(limit)},
    )


def create_thread(
    mode: str,
    role: str = "claims_officer",
    title: str | None = None,
    claim_id: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"mode": mode}
    if title is not None and title.strip():
        payload["title"] = title.strip()
    if claim_id is not None and claim_id.strip():
        payload["claim_id"] = claim_id.strip()
    return _request(
        "POST",
        "/threads",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        json_payload=payload,
    )


def get_thread(
    thread_id: str,
    role: str = "claims_officer",
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    safe_thread_id = quote(thread_id, safe="")
    return _request(
        "GET",
        f"/threads/{safe_thread_id}",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
    )


def update_thread_meta(
    thread_id: str,
    role: str = "claims_officer",
    title: str | None = None,
    claim_id: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    safe_thread_id = quote(thread_id, safe="")
    payload: dict[str, Any] = {}
    if title is not None:
        payload["title"] = title
    if claim_id is not None:
        payload["claim_id"] = claim_id
    return _request(
        "PATCH",
        f"/threads/{safe_thread_id}",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        json_payload=payload,
    )


def delete_thread(
    thread_id: str,
    role: str = "claims_officer",
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    safe_thread_id = quote(thread_id, safe="")
    return _request(
        "DELETE",
        f"/threads/{safe_thread_id}",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
    )


def get_thread_messages(
    thread_id: str,
    role: str = "claims_officer",
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    safe_thread_id = quote(thread_id, safe="")
    return _request(
        "GET",
        f"/threads/{safe_thread_id}/messages",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
    )


def append_thread_message(
    thread_id: str,
    sender: str,
    content: str,
    role: str = "claims_officer",
    payload: dict[str, Any] | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    safe_thread_id = quote(thread_id, safe="")
    payload_data: dict[str, Any] = {}
    if payload is not None:
        payload_data = payload
    return _request(
        "POST",
        f"/threads/{safe_thread_id}/messages",
        base_url=base_url,
        timeout=timeout,
        headers=_build_headers(role),
        json_payload={
            "sender": sender,
            "content": content,
            "payload": payload_data,
        },
    )
