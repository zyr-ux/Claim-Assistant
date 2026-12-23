from pathlib import Path
from typing import Any

from claim_assistant.agents.assessment_agent.assessment_graph import build_claim_graph
from claim_assistant.agents.assessment_agent.review_flow import (
    resume_human_review,
    run_preliminary_assessment,
    submit_for_human_review,
)
from claim_assistant.models import ReviewRequest


def _stub_empty_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
    del kwargs
    return []


def test_claim_graph_not_found(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "test_kh.db"
    graph = build_claim_graph()
    result = run_preliminary_assessment(
        claim_id="CLM-9999",
        thread_id="thread-not-found",
        graph=graph,
        db_path=db,
    )
    assert result["recommendation"] == ""
    assert result["error"] == "CLAIM_NOT_FOUND"


def test_claim_graph_hitl_interrupt_and_resume(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "test_kh.db"
    graph = build_claim_graph()
    thread_id = "thread-clm-1001"

    paused = run_preliminary_assessment(
        claim_id="CLM-1001",
        thread_id=thread_id,
        graph=graph,
        db_path=db,
    )
    assert paused["recommendation"] == "needs_review"
    assert paused["human_decision"] is None

    review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-clm-1001",
        db_path=db,
        graph=graph,
    )
    assert isinstance(review, ReviewRequest)
    resumed = resume_human_review(
        review_id=review.review_id,
        thread_id=thread_id,
        decision="approve",
        reviewer_id="rev-01",
        graph=graph,
        db_path=db,
    )
    assert resumed["ok"] is True
    assert resumed["workflow_state"]["human_decision"]["decision"] == "approve"


def test_claim_graph_default_checkpointer_and_no_overwrite(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "test_kh_default.db"
    thread_id = "thread-default-cp-1001"

    paused = run_preliminary_assessment(
        claim_id="CLM-1001",
        thread_id=thread_id,
        db_path=db,
    )
    assert paused["recommendation"] == "needs_review"

    review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-default-cp-1001",
        db_path=db,
    )
    assert isinstance(review, ReviewRequest)
    resumed = resume_human_review(
        review_id=review.review_id,
        thread_id=thread_id,
        decision="approve",
        reviewer_id="rev-01",
        db_path=db,
    )
    assert resumed["ok"] is True
    assert resumed["workflow_state"]["human_decision"]["decision"] == "approve"

    duplicate = resume_human_review(
        review_id=review.review_id,
        thread_id=thread_id,
        decision="reject",
        reviewer_id="rev-02",
        reason="Should not overwrite",
        db_path=db,
    )
    assert duplicate["ok"] is False
