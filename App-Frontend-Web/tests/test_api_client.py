from typing import Any

import httpx

from claim_assistant_web.api_client import (
    append_thread_message,
    check_health,
    create_thread,
    delete_thread,
    get_thread,
    get_thread_messages,
    list_threads,
    stream_knowledge_query,
    stream_preliminary_assessment,
    submit_review_decision,
    update_thread_meta,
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


def test_threads_api_client_crud(monkeypatch: Any) -> None:
    def _threads_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/threads":
            return httpx.Response(201, json={"thread_id": "chat-1", "mode": "chat", "title": "New Chat"})
        if request.method == "GET" and path == "/threads":
            return httpx.Response(200, json={"threads": [{"thread_id": "chat-1", "mode": "chat", "title": "New Chat"}]})
        if request.method == "GET" and path == "/threads/chat-1":
            return httpx.Response(200, json={"thread_id": "chat-1", "mode": "chat", "title": "New Chat"})
        if request.method == "PATCH" and path == "/threads/chat-1":
            return httpx.Response(200, json={"thread_id": "chat-1", "mode": "chat", "title": "Renamed"})
        if request.method == "POST" and path == "/threads/chat-1/messages":
            return httpx.Response(201, json={"id": 1, "thread_id": "chat-1", "sender": "user", "content": "hi"})
        if request.method == "GET" and path == "/threads/chat-1/messages":
            return httpx.Response(200, json={"messages": [{"id": 1, "sender": "user", "content": "hi"}]})
        if request.method == "DELETE" and path == "/threads/chat-1":
            return httpx.Response(200, json={"deleted": True, "thread_id": "chat-1"})
        return httpx.Response(404, json={"error_code": "THREAD_NOT_FOUND", "message": "Thread not found"})

    transport = httpx.MockTransport(_threads_handler)
    original_client = httpx.Client

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr("claim_assistant_web.api_client.httpx.Client", _patched_client)

    created = create_thread(mode="chat", role="claims_officer", title="New Chat")
    assert created["ok"] is True
    assert created["thread_id"] == "chat-1"

    listed = list_threads(role="claims_officer", limit=10)
    assert listed["ok"] is True
    assert len(listed["threads"]) == 1

    fetched = get_thread("chat-1", role="claims_officer")
    assert fetched["ok"] is True
    assert fetched["title"] == "New Chat"

    updated = update_thread_meta("chat-1", role="claims_officer", title="Renamed")
    assert updated["ok"] is True
    assert updated["title"] == "Renamed"

    appended = append_thread_message("chat-1", sender="user", content="hi", role="claims_officer")
    assert appended["ok"] is True
    assert appended["content"] == "hi"

    messages = get_thread_messages("chat-1", role="claims_officer")
    assert messages["ok"] is True
    assert len(messages["messages"]) == 1

    deleted = delete_thread("chat-1", role="claims_officer")
    assert deleted["ok"] is True
    assert deleted["deleted"] is True

    missing = get_thread("missing", role="claims_officer")
    assert missing["ok"] is False
    assert missing["error_code"] == "THREAD_NOT_FOUND"
