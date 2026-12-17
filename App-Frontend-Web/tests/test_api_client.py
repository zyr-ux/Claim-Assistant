from typing import Any

import httpx

from knowledge_hub_web.api_client import (
    check_health,
    query_knowledge,
    stream_preliminary_assessment,
    submit_review_decision,
)


def test_query_knowledge_and_error_parsing(monkeypatch: Any) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("X-User-Role") == "guest":
            return httpx.Response(
                403,
                json={"error_code": "FORBIDDEN", "message": "Unauthorized role"},
                headers={"X-Correlation-Id": "corr-403"},
            )
        return httpx.Response(
            200,
            json={"answer": "Covered under POL-001.", "citations": [], "retrieved_count": 1},
            headers={"X-Correlation-Id": "corr-200"},
        )

    transport = httpx.MockTransport(_handler)
    original_client = httpx.Client

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr("knowledge_hub_web.api_client.httpx.Client", _patched_client)

    ok_res = query_knowledge(question="Is windscreen covered?", role="claims_officer", session_id="s-1")
    assert ok_res["ok"] is True
    assert ok_res["correlation_id"] == "corr-200"

    err_res = query_knowledge(question="Is windscreen covered?", role="guest")
    assert err_res["ok"] is False
    assert err_res["status_code"] == 403
    assert err_res["error_code"] == "FORBIDDEN"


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

    monkeypatch.setattr("knowledge_hub_web.api_client.httpx.Client", _patched_client)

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

    monkeypatch.setattr("knowledge_hub_web.api_client.httpx.Client", _patched_client)

    events = list(stream_preliminary_assessment(claim_id="CLM-1004", thread_id="t-bad", role="claims_officer"))
    assert len(events) == 1
    assert events[0]["event"] == "failed"
    assert events[0]["error_code"] == "INVALID_STREAM_PAYLOAD"
    assert events[0]["correlation_id"] == "corr-bad"


def test_review_decision_and_unreachable_health(monkeypatch: Any) -> None:
    def _broken_client(*args: Any, **kwargs: Any) -> httpx.Client:
        del args, kwargs
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("knowledge_hub_web.api_client.httpx.Client", _broken_client)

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
