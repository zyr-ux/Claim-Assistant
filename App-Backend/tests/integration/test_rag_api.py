import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from claim_assistant.api.main import create_app


def _make_client() -> TestClient:
    return TestClient(create_app())


@pytest.mark.parametrize(
    ("path", "body", "provider", "error_code"),
    [
        (
            "/knowledge/query",
            {"question": "What is the deductible?"},
            "claim_assistant.agents.chat_agent.chat_graph.build_chat_model",
            "QUERY_ERROR",
        ),
        (
            "/claims/CLM-1001/preliminary-assessment",
            {"thread_id": "provider-timeout", "stream": True},
            "claim_assistant.agents.assessment_agent.nodes.build_chat_model",
            "ASSESSMENT_ERROR",
        ),
    ],
)
def test_stream_ends_with_safe_failure_on_provider_timeout(
    path: str,
    body: dict[str, Any],
    provider: str,
    error_code: str,
    monkeypatch: pytest.MonkeyPatch,
    offline_llm: None,
) -> None:
    def time_out() -> Any:
        raise TimeoutError("private upstream error")

    monkeypatch.setattr(provider, time_out)
    response = _make_client().post(path, json=body)
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [event for event in events if event["event"] == "failed"] == [events[-1]]
    assert events[-1]["error_code"] == error_code
    assert "private upstream error" not in response.text


def test_health_and_correlation_id(monkeypatch: Any, tmp_path: Path) -> None:
    db_file = tmp_path / "health.db"

    def _stub_sqlite() -> sqlite3.Connection:
        conn = sqlite3.connect(str(db_file))
        conn.row_factory = sqlite3.Row
        return conn

    class _StubCollection:
        def count(self) -> int:
            return 0

    def _stub_chroma() -> _StubCollection:
        return _StubCollection()

    monkeypatch.setattr("claim_assistant.api.main.get_sqlite_connection", _stub_sqlite)
    monkeypatch.setattr("claim_assistant.api.main.get_chroma_collection", _stub_chroma)

    client = _make_client()
    response = client.get("/health", headers={"X-Correlation-Id": "corr-123"})
    assert response.status_code == 200
    assert response.headers["X-Correlation-Id"] == "corr-123"
    body = response.json()
    assert body["status"] == "ok"
    assert body["sqlite_ready"] is True
    assert body["chroma_ready"] is True


def test_health_degraded_and_unhandled_error_envelope(monkeypatch: Any) -> None:
    def _broken_sqlite() -> sqlite3.Connection:
        raise RuntimeError("db down")

    def _broken_chroma() -> Any:
        raise RuntimeError("chroma down")

    monkeypatch.setattr("claim_assistant.api.main.get_sqlite_connection", _broken_sqlite)
    monkeypatch.setattr("claim_assistant.api.main.get_chroma_collection", _broken_chroma)

    client = _make_client()
    degraded = client.get("/health")
    assert degraded.status_code == 200
    body = degraded.json()
    assert body["status"] == "degraded"
    assert body["sqlite_ready"] is False
    assert body["chroma_ready"] is False

    def _crash_ingest(document_id: str | None = None) -> dict[str, Any]:
        del document_id
        raise RuntimeError("secret connection string")

    monkeypatch.setattr("claim_assistant.api.routes.documents.ingest_knowledge_corpus", _crash_ingest)
    crash_client = TestClient(create_app(), raise_server_exceptions=False)
    err_res = crash_client.post("/documents/ingest")
    assert err_res.status_code == 500
    err_body = err_res.json()
    assert err_body["error_code"] == "INTERNAL_SERVER_ERROR"
    assert "secret connection string" not in err_body["message"]


def test_ingest_documents_route(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def _stub_ingest(document_id: str | None = None) -> dict[str, Any]:
        captured["document_id"] = document_id
        return {"ok": True, "indexed_chunks": 12, "valid_documents": 3, "metadata_errors": []}

    monkeypatch.setattr("claim_assistant.api.routes.documents.ingest_knowledge_corpus", _stub_ingest)

    client = _make_client()
    res_all = client.post("/documents/ingest")
    assert res_all.status_code == 200
    assert res_all.json()["indexed_chunks"] == 12
    assert captured["document_id"] is None

    res_one = client.post("/documents/ingest", json={"document_id": "POL-001"})
    assert res_one.status_code == 200
    assert captured["document_id"] == "POL-001"

    forbidden = client.post("/documents/ingest", headers={"X-User-Role": "guest"})
    assert forbidden.status_code == 403
    assert forbidden.json()["error_code"] == "FORBIDDEN"

    blank_doc = client.post("/documents/ingest", json={"document_id": "   "})
    assert blank_doc.status_code == 400
    assert blank_doc.json()["error_code"] == "INVALID_INPUT"


def test_knowledge_query_route_and_role_guard(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def _stub_stream(
        question: str,
        role: str = "claims_officer",
        top_k: int = 5,
        source_types: list[str] | None = None,
        session_id: str | None = None,
    ) -> Any:
        del question
        captured["role"] = role
        captured["session_id"] = session_id
        captured["top_k"] = top_k
        captured["source_types"] = source_types
        yield {"event": "step", "node": "input_guardrail", "label": "Checked input guardrails", "detail": ""}
        yield {
            "event": "tool_call",
            "node": "chat_agent",
            "tool": "tool_search_knowledge",
            "label": "Using `tool_search_knowledge`",
            "detail": "Query: `theft`",
        }
        yield {
            "event": "completed",
            "node": "finalize_chat",
            "route": "chat",
            "answer": "Covered under POL-001.",
            "citations": [],
            "retrieved_count": 1,
        }

    monkeypatch.setattr("claim_assistant.api.routes.knowledge.stream_knowledge_base", _stub_stream)

    client = _make_client()

    forbidden = client.post(
        "/knowledge/query",
        json={"question": "Is theft covered?"},
        headers={"X-User-Role": "external_guest"},
    )
    assert forbidden.status_code == 403

    invalid = client.post(
        "/knowledge/query",
        json={"question": "   "},
        headers={"X-User-Role": "claims_officer"},
    )
    assert invalid.status_code == 400

    ok_res = client.post(
        "/knowledge/query",
        json={"question": "Is theft covered?", "source_types": ["policy"], "top_k": 3},
        headers={"X-User-Role": "claims_reviewer", "X-Session-Id": "sess-99"},
    )
    assert ok_res.status_code == 200
    ok_events = []
    for raw_line in ok_res.text.splitlines():
        if raw_line.strip():
            ok_events.append(json.loads(raw_line))
    assert len(ok_events) == 3
    assert ok_events[1]["event"] == "tool_call"
    assert ok_events[2]["answer"] == "Covered under POL-001."
    assert captured["role"] == "claims_reviewer"
    assert captured["session_id"] == "sess-99"
    assert captured["top_k"] == 3
    assert captured["source_types"] == ["policy"]

    body_override = client.post(
        "/knowledge/query",
        json={"question": "Is theft covered?", "session_id": "sess-body"},
        headers={"X-User-Role": "claims_officer", "X-Session-Id": "sess-header"},
    )
    assert body_override.status_code == 200
    assert captured["session_id"] == "sess-body"

    bad_top_k = client.post(
        "/knowledge/query",
        json={"question": "Is theft covered?", "top_k": 0},
        headers={"X-User-Role": "claims_officer"},
    )
    assert bad_top_k.status_code == 422
    assert bad_top_k.json()["error_code"] == "VALIDATION_ERROR"


def test_claim_details_and_preliminary_assessment_routes(monkeypatch: Any, tmp_path: Path, offline_llm: None) -> None:
    del offline_llm
    db_file = tmp_path / "api_claims.db"

    def _temp_sqlite(db_path: Path | None = None) -> sqlite3.Connection:
        target = db_path
        if target is None:
            target = db_file
        conn = sqlite3.connect(str(target))
        conn.row_factory = sqlite3.Row
        return conn

    def _empty_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return []

    monkeypatch.setattr("claim_assistant.repositories.audit_repository.get_sqlite_connection", _temp_sqlite)
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _empty_retrieve)

    client = _make_client()

    claims_list = client.get("/claims")
    assert claims_list.status_code == 200
    assert len(claims_list.json()["claims"]) == 10

    found = client.get("/claims/CLM-1001")
    assert found.status_code == 200
    assert found.json()["claim_id"] == "CLM-1001"

    missing = client.get("/claims/CLM-9999")
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "CLAIM_NOT_FOUND"

    missing_assess = client.post(
        "/claims/CLM-9999/preliminary-assessment",
        json={"thread_id": "thr-missing", "stream": False},
    )
    assert missing_assess.status_code == 404

    missing_stream = client.post(
        "/claims/CLM-9999/preliminary-assessment",
        json={"thread_id": "thr-missing-stream", "stream": True},
    )
    assert missing_stream.status_code == 404

    assessed = client.post(
        "/claims/CLM-1001/preliminary-assessment",
        json={"thread_id": "thr-real-1", "max_steps": 10, "stream": False},
    )
    assert assessed.status_code == 200
    assert assessed.json()["recommendation"] == "needs_review"

    streamed = client.post(
        "/claims/CLM-1001/preliminary-assessment",
        json={"thread_id": "thr-real-stream-1", "stream": True},
    )
    assert streamed.status_code == 200
    lines = streamed.text.strip().splitlines()
    assert len(lines) >= 5
    event_names = []
    for line in lines:
        event_names.append(json.loads(line)["event"])
    assert event_names[0] == "claim_loaded"
    assert "review_required" in event_names

    stream_audit = client.get("/cases/CLM-1001/audit")
    assert stream_audit.status_code == 200
    assert len(stream_audit.json()["events"]) == 2


def test_review_lifecycle_and_audit_routes(monkeypatch: Any, tmp_path: Path) -> None:
    db_file = tmp_path / "api_reviews.db"

    def _temp_sqlite(db_path: Path | None = None) -> sqlite3.Connection:
        target = db_path
        if target is None:
            target = db_file
        conn = sqlite3.connect(str(target))
        conn.row_factory = sqlite3.Row
        return conn

    class _StubGraph:
        def invoke(self, state: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
            del state, config
            return {"human_decision": {"decision": "approve"}, "recommendation": "approved"}

    def _stub_build_graph() -> _StubGraph:
        return _StubGraph()

    monkeypatch.setattr("claim_assistant.repositories.review_repository.get_sqlite_connection", _temp_sqlite)
    monkeypatch.setattr("claim_assistant.repositories.audit_repository.get_sqlite_connection", _temp_sqlite)
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.review_flow.build_claim_graph", _stub_build_graph)

    client = _make_client()

    missing_claim_review = client.post(
        "/claims/CLM-9999/submit-for-review",
        json={
            "thread_id": "thr-missing",
            "ai_recommendation": "ready_for_human_review",
            "summary": "Unknown",
            "idempotency_key": "idem-missing",
        },
        headers={"X-User-Role": "claims_officer"},
    )
    assert missing_claim_review.status_code == 404

    submit_res = client.post(
        "/claims/CLM-1004/submit-for-review",
        json={
            "thread_id": "thr-1004",
            "ai_recommendation": "ready_for_human_review",
            "summary": "All checks passed.",
            "idempotency_key": "idem-1004-1",
        },
        headers={"X-User-Role": "claims_officer"},
    )
    assert submit_res.status_code == 200
    review_id = submit_res.json()["review"]["review_id"]

    dup_res = client.post(
        "/claims/CLM-1004/submit-for-review",
        json={
            "thread_id": "thr-1004",
            "ai_recommendation": "ready_for_human_review",
            "summary": "All checks passed.",
            "idempotency_key": "idem-1004-1",
        },
        headers={"X-User-Role": "claims_officer"},
    )
    assert dup_res.status_code == 200
    assert dup_res.json()["review"]["review_id"] == review_id

    idem_conflict = client.post(
        "/claims/CLM-1001/submit-for-review",
        json={
            "thread_id": "thr-1001",
            "ai_recommendation": "ready_for_human_review",
            "summary": "Different claim",
            "idempotency_key": "idem-1004-1",
        },
        headers={"X-User-Role": "claims_officer"},
    )
    assert idem_conflict.status_code == 409
    assert idem_conflict.json()["error_code"] == "IDEMPOTENCY_CONFLICT"

    pending_queue = client.get("/reviews?status=pending")
    assert pending_queue.status_code == 200
    assert len(pending_queue.json()["reviews"]) == 1
    assert pending_queue.json()["reviews"][0]["review_id"] == review_id

    get_rev = client.get(f"/reviews/{review_id}")
    assert get_rev.status_code == 200
    assert get_rev.json()["review"]["status"] == "pending"

    officer_denied = client.post(
        f"/reviews/{review_id}/decision",
        json={"decision": "approve", "reviewer_id": "off-1"},
        headers={"X-User-Role": "claims_officer"},
    )
    assert officer_denied.status_code == 403

    invalid_decision = client.post(
        f"/reviews/{review_id}/decision",
        json={"decision": "override", "reviewer_id": "rev-1"},
        headers={"X-User-Role": "claims_reviewer"},
    )
    assert invalid_decision.status_code == 422

    approved = client.post(
        f"/reviews/{review_id}/decision",
        json={"decision": "approve", "reviewer_id": "rev-1", "reason": "Confirmed"},
        headers={"X-User-Role": "claims_reviewer"},
    )
    assert approved.status_code == 200
    assert approved.json()["review"]["status"] == "completed"

    duplicate_decision = client.post(
        f"/reviews/{review_id}/decision",
        json={"decision": "approve", "reviewer_id": "rev-2"},
        headers={"X-User-Role": "claims_reviewer"},
    )
    assert duplicate_decision.status_code == 409
    assert duplicate_decision.json()["error_code"] == "REVIEW_ALREADY_COMPLETED"

    reject_submit = client.post(
        "/claims/CLM-1002/submit-for-review",
        json={
            "thread_id": "thr-1002",
            "ai_recommendation": "needs_review",
            "summary": "Check bumper",
            "idempotency_key": "idem-1002-reject",
        },
        headers={"X-User-Role": "claims_officer"},
    )
    assert reject_submit.status_code == 200
    reject_review_id = reject_submit.json()["review"]["review_id"]

    rejected = client.post(
        f"/reviews/{reject_review_id}/decision",
        json={"decision": "reject", "reviewer_id": "rev-2", "reason": "Confirmed with surveyor"},
        headers={"X-User-Role": "claims_reviewer"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["review"]["decision"] == "reject"

    missing_review = client.post(
        "/reviews/REV-UNKNOWN/decision",
        json={"decision": "approve", "reviewer_id": "rev-1"},
        headers={"X-User-Role": "claims_reviewer"},
    )
    assert missing_review.status_code == 404
    assert missing_review.json()["error_code"] == "REVIEW_NOT_FOUND"

    audit_res = client.get("/cases/CLM-1004/audit")
    assert audit_res.status_code == 200
    events = audit_res.json()["events"]
    assert len(events) >= 2
    event_types = []
    for item in events:
        event_types.append(item["event_type"])
    assert "review_requested" in event_types
    assert "review_decision" in event_types
