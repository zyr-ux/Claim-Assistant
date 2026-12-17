import json
from collections.abc import Iterator
from typing import Any

import httpx

from knowledge_hub_web.config import API_BASE_URL

_DEFAULT_HTTPX_CLIENT = httpx.Client
_SHARED_CLIENTS: dict[tuple[str, float], httpx.Client] = {}


def _get_client(base_url: str, timeout: float) -> httpx.Client:
    if httpx.Client is not _DEFAULT_HTTPX_CLIENT:
        return httpx.Client(base_url=base_url, timeout=timeout)
    cache_key = (base_url, timeout)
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


def check_health(base_url: str = API_BASE_URL, timeout: float = 5.0) -> dict[str, Any]:
    try:
        client = _get_client(base_url, timeout)
        response = client.get("/health")
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "error_code": "CONNECTION_ERROR",
            "message": f"Cannot reach backend at {base_url}: {type(exc).__name__}",
        }


def ingest_documents(
    role: str,
    document_id: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 120.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if document_id is not None and document_id.strip():
        payload["document_id"] = document_id.strip()

    try:
        client = _get_client(base_url, timeout)
        if payload:
            response = client.post("/documents/ingest", json=payload, headers=_build_headers(role))
        else:
            response = client.post("/documents/ingest", headers=_build_headers(role))
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}


def query_knowledge(
    question: str,
    role: str,
    session_id: str | None = None,
    source_types: list[str] | None = None,
    top_k: int = 5,
    base_url: str = API_BASE_URL,
    timeout: float = 60.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "question": question,
        "top_k": top_k,
    }
    if source_types:
        payload["source_types"] = source_types
    if session_id is not None and session_id.strip():
        payload["session_id"] = session_id.strip()

    try:
        client = _get_client(base_url, timeout)
        response = client.post(
            "/knowledge/query",
            json=payload,
            headers=_build_headers(role, session_id=session_id),
        )
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}


def list_claims(role: str, base_url: str = API_BASE_URL, timeout: float = 15.0) -> dict[str, Any]:
    try:
        client = _get_client(base_url, timeout)
        response = client.get("/claims", headers=_build_headers(role))
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}


def get_claim(claim_id: str, role: str, base_url: str = API_BASE_URL, timeout: float = 15.0) -> dict[str, Any]:
    try:
        client = _get_client(base_url, timeout)
        response = client.get(f"/claims/{claim_id}", headers=_build_headers(role))
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}


def stream_preliminary_assessment(
    claim_id: str,
    thread_id: str,
    role: str,
    max_steps: int = 10,
    base_url: str = API_BASE_URL,
    timeout: float = 120.0,
) -> Iterator[dict[str, Any]]:
    payload = {
        "thread_id": thread_id,
        "max_steps": max_steps,
        "stream": True,
    }
    try:
        client = _get_client(base_url, timeout)
        with client.stream(
            "POST",
            f"/claims/{claim_id}/preliminary-assessment",
            json=payload,
            headers=_build_headers(role),
        ) as response:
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
                        "error": err.get("message", "Assessment failed"),
                        "correlation_id": correlation_id,
                    }
                    return

                for line in response.iter_lines():
                    cleaned = line.strip()
                    if not cleaned:
                        continue
                    event = json.loads(cleaned)
                    event["correlation_id"] = correlation_id
                    yield event
    except httpx.HTTPError as exc:
        yield {"event": "failed", "error_code": "CONNECTION_ERROR", "error": str(exc)}


def submit_claim_for_review(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    role: str,
    base_url: str = API_BASE_URL,
    timeout: float = 30.0,
) -> dict[str, Any]:
    payload = {
        "thread_id": thread_id,
        "ai_recommendation": ai_recommendation,
        "summary": summary,
        "idempotency_key": idempotency_key,
    }
    try:
        client = _get_client(base_url, timeout)
        response = client.post(
            f"/claims/{claim_id}/submit-for-review",
            json=payload,
            headers=_build_headers(role),
        )
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}


def list_reviews(
    role: str,
    status: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    params: dict[str, str] = {}
    if status is not None and status.strip():
        params["status"] = status.strip()
    try:
        client = _get_client(base_url, timeout)
        response = client.get("/reviews", params=params, headers=_build_headers(role))
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}


def submit_review_decision(
    review_id: str,
    decision: str,
    reviewer_id: str,
    role: str,
    reason: str | None = None,
    base_url: str = API_BASE_URL,
    timeout: float = 60.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "decision": decision,
        "reviewer_id": reviewer_id,
        "reason": reason,
    }
    try:
        client = _get_client(base_url, timeout)
        response = client.post(
            f"/reviews/{review_id}/decision",
            json=payload,
            headers=_build_headers(role),
        )
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}


def get_case_audit(
    case_id: str,
    role: str,
    base_url: str = API_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    try:
        client = _get_client(base_url, timeout)
        response = client.get(f"/cases/{case_id}/audit", headers=_build_headers(role))
        return _parse_response(response)
    except httpx.HTTPError as exc:
        return {"ok": False, "error_code": "CONNECTION_ERROR", "message": str(exc)}
