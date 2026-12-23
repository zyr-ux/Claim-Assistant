from pathlib import Path

import pytest
from httpx import MockTransport, Request, Response

from claim_assistant.config.genai import _GeminiEmbeddings
from claim_assistant.observability.audit import get_case_audit_events, record_tool_audit_event
from claim_assistant.observability.progress_events import map_graph_update_to_event
from claim_assistant.observability.tracing import citation_only_fallback


def test_map_graph_update_to_event() -> None:
    loaded = map_graph_update_to_event("load_claim", {"claim": {"claim_id": "CLM-1001"}})
    assert loaded["event"] == "claim_loaded"

    failed = map_graph_update_to_event("load_claim", {"error": "CLAIM_NOT_FOUND"})
    assert failed["event"] == "failed"

    review_req = map_graph_update_to_event("human_review", {"recommendation": "ready_for_human_review"})
    assert review_req["event"] == "review_required"

    completed = map_graph_update_to_event("human_review", {"human_decision": {"decision": "approve"}})
    assert completed["event"] == "completed"


def test_embedding_provider_uses_native_timeout_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
    request_timeouts: list[float] = []

    def respond(request: Request) -> Response:
        request_timeouts.append(request.extensions["timeout"]["read"])
        if len(request_timeouts) == 1:
            return Response(503, json={"error": {"code": 503, "message": "Temporary outage", "status": "UNAVAILABLE"}})
        return Response(200, json={"embeddings": [{"values": [0.1, 0.2]}]})

    embeddings = _GeminiEmbeddings(
        model="models/gemini-embedding-001",
        client_args={"transport": MockTransport(respond)},
    )
    assert embeddings.embed_query("windscreen") == [0.1, 0.2]
    assert request_timeouts == [15.0, 15.0]


def test_citation_only_fallback() -> None:
    empty = citation_only_fallback("What is covered?", [])
    assert empty["fallback_used"] is True
    assert "Insufficient evidence" in empty["answer"]
    assert empty["citations"] == []

    chunks = [
        {
            "chunk_id": "POL-001-chunk-0",
            "text": "Windscreen damage is covered.",
            "metadata": {"document_id": "POL-001", "source_type": "policy"},
        }
    ]
    res = citation_only_fallback("What is covered?", chunks)
    assert res["fallback_used"] is True
    assert "POL-001" in res["answer"]
    assert len(res["citations"]) == 1


def test_record_tool_audit_event(tmp_path: Path) -> None:
    db = tmp_path / "obs_audit.db"
    record_tool_audit_event(
        case_id="CLM-1004",
        tool_name="get_claim_details",
        status="ok",
        duration_ms=12.5,
        db_path=db,
    )
    events = get_case_audit_events("CLM-1004", db_path=db)
    assert len(events) == 1
    assert events[0]["event_type"] == "tool_call"
    assert events[0]["details"]["tool_name"] == "get_claim_details"
