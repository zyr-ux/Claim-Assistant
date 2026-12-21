import time
from pathlib import Path

import pytest

from claim_assistant.observability.audit import get_case_audit_events, record_tool_audit_event
from claim_assistant.observability.progress_events import map_graph_update_to_event
from claim_assistant.observability.tracing import call_with_reliability, citation_only_fallback


def test_map_graph_update_to_event() -> None:
    loaded = map_graph_update_to_event("load_claim", {"claim": {"claim_id": "CLM-1001"}})
    assert loaded["event"] == "claim_loaded"

    failed = map_graph_update_to_event("load_claim", {"error": "CLAIM_NOT_FOUND"})
    assert failed["event"] == "failed"

    review_req = map_graph_update_to_event("human_review", {"recommendation": "ready_for_human_review"})
    assert review_req["event"] == "review_required"

    completed = map_graph_update_to_event("human_review", {"human_decision": {"decision": "approve"}})
    assert completed["event"] == "completed"


def test_call_with_reliability_retries_transient_only() -> None:
    attempts = {"count": 0}

    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ConnectionError("temporary network issue")
        return "ok"

    assert call_with_reliability(flaky_call, timeout_seconds=2.0, max_retries=2, backoff_seconds=0.01) == "ok"
    assert attempts["count"] == 2

    val_attempts = {"count": 0}

    def validation_error_call() -> str:
        val_attempts["count"] += 1
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        call_with_reliability(validation_error_call, timeout_seconds=2.0, max_retries=2, backoff_seconds=0.01)
    assert val_attempts["count"] == 1


def test_call_with_reliability_timeout() -> None:
    def slow_call() -> str:
        time.sleep(0.2)
        return "done"

    with pytest.raises(TimeoutError):
        call_with_reliability(slow_call, timeout_seconds=0.02, max_retries=0, backoff_seconds=0.01)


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
