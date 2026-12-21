from typing import Any

import httpx

from claim_assistant_web.api_client import (
    check_health,
    stream_knowledge_query,
    stream_preliminary_assessment,
    submit_review_decision,
)


def test_stream_assessment_and_connection_error(monkeypatch: Any) -> None:
    def _stream_handler(request: httpx.Request) -> httpx.Response:
        if "CLM-9999" in str(request.url):
            return httpx.Response(
                404,
                json={"error_code": "CLAIM_NOT_FOUND", "message": "Claim not found"},
                headers={"X-Correlation-Id": "corr-404"},
            )
        ndjson = (
            '{"event": "claim_loaded", "node": "load_claim", "update": {"claim": {"claim_id": "CLM-1004"}}}\n'
            '{"event": "specialists_completed", "node": "prepare_assessment", '
            '"update": {"recommendation": "needs_information"}}\n'
        )
        return httpx.Response(
            200,
            content=ndjson.encode("utf-8"),
            headers={"X-Correlation-Id": "corr-stream", "content-type": "application/x-ndjson"},
        )

    transport = httpx.MockTransport(_stream_handler)
    original_client = httpx.Client

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr("claim_assistant_web.api_client.httpx.Client", _patched_client)

    events = list(stream_preliminary_assessment(claim_id="CLM-1004", thread_id="t-1", role="claims_officer"))
    assert len(events) == 2
    assert events[0]["event"] == "claim_loaded"
    assert events[1]["correlation_id"] == "corr-stream"

    err_events = list(stream_preliminary_assessment(claim_id="CLM-9999", thread_id="t-2", role="claims_officer"))
    assert len(err_events) == 1
    assert err_events[0]["event"] == "failed"
    assert err_events[0]["error_code"] == "CLAIM_NOT_FOUND"


def test_stream_assessment_malformed_ndjson(monkeypatch: Any) -> None:
    def _bad_stream_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            content=b"not-valid-json\n",
            headers={"X-Correlation-Id": "corr-bad", "content-type": "application/x-ndjson"},
        )

    transport = httpx.MockTransport(_bad_stream_handler)
    original_client = httpx.Client

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr("claim_assistant_web.api_client.httpx.Client", _patched_client)

    events = list(stream_preliminary_assessment(claim_id="CLM-1004", thread_id="t-bad", role="claims_officer"))
    assert len(events) == 1
    assert events[0]["event"] == "failed"
    assert events[0]["error_code"] == "INVALID_STREAM_PAYLOAD"
    assert events[0]["correlation_id"] == "corr-bad"


def test_review_decision_and_unreachable_health(monkeypatch: Any) -> None:
    def _broken_client(*args: Any, **kwargs: Any) -> httpx.Client:
        del args, kwargs
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("claim_assistant_web.api_client.httpx.Client", _broken_client)

    health = check_health()
    assert health["ok"] is False
    assert health["error_code"] == "CONNECTION_ERROR"

    dec = submit_review_decision(
        review_id="REV-1",
        decision="approve",
        reviewer_id="rev-1",
        role="claims_reviewer",
    )
    assert dec["ok"] is False
    assert dec["error_code"] == "CONNECTION_ERROR"


def test_stream_knowledge_query_and_error(monkeypatch: Any) -> None:
    def _stream_handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-User-Role") == "guest":
            return httpx.Response(
                403,
                json={"error_code": "FORBIDDEN", "message": "Unauthorized role"},
                headers={"X-Correlation-Id": "corr-403"},
            )
        ndjson = (
            '{"event": "tool_call", "label": "Using `tool_search_knowledge`", "detail": "Query: `theft`"}\n'
            '{"event": "completed", "answer": "Covered.", "citations": [], "retrieved_count": 1}\n'
        )
        return httpx.Response(
            200,
            content=ndjson.encode("utf-8"),
            headers={"X-Correlation-Id": "corr-chat", "content-type": "application/x-ndjson"},
        )

    transport = httpx.MockTransport(_stream_handler)
    original_client = httpx.Client

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr("claim_assistant_web.api_client.httpx.Client", _patched_client)

    events = list(stream_knowledge_query(question="Is theft covered?", role="claims_officer", session_id="s-1"))
    assert len(events) == 2
    assert events[0]["event"] == "tool_call"
    assert events[1]["event"] == "completed"
    assert events[1]["correlation_id"] == "corr-chat"

    err_events = list(stream_knowledge_query(question="Is theft covered?", role="guest"))
    assert len(err_events) == 1
    assert err_events[0]["event"] == "failed"
    assert err_events[0]["error_code"] == "FORBIDDEN"
