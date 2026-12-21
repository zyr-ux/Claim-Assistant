from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from claim_assistant.agents.assessment_agent.assessment_graph import build_claim_graph
from claim_assistant.agents.assessment_agent.review_flow import (
    resume_human_review,
    run_preliminary_assessment,
    submit_for_human_review,
)
from claim_assistant.repositories.audit_repository import get_audit_timeline


def _stub_empty_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
    del kwargs
    return []


def test_human_review_approve_branch(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "hitl_approve.db"
    graph = build_claim_graph(checkpointer=MemorySaver())
    thread_id = "hitl-approve-1001"

    paused = run_preliminary_assessment(
        claim_id="CLM-1001",
        thread_id=thread_id,
        graph=graph,
        db_path=db,
    )
    assert paused["recommendation"] == "ready_for_human_review"
    assert paused["human_decision"] is None

    review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-approve-1001",
        db_path=db,
    )
    resumed = resume_human_review(
        review_id=review["review_id"],
        thread_id=thread_id,
        decision="approve",
        reviewer_id="rev-approve-1",
        graph=graph,
        db_path=db,
    )
    assert resumed["ok"] is True
    assert resumed["workflow_state"]["human_decision"]["decision"] == "approve"

    timeline = get_audit_timeline("CLM-1001", db_path=db)
    assert len(timeline) == 3
    assert timeline[2]["event_type"] == "review_decision"


def test_human_review_override_branch_requires_reason(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "hitl_override.db"
    graph = build_claim_graph(checkpointer=MemorySaver())
    thread_id = "hitl-override-1001"

    paused = run_preliminary_assessment(
        claim_id="CLM-1001",
        thread_id=thread_id,
        graph=graph,
        db_path=db,
    )
    review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-override-1001",
        db_path=db,
    )

    missing_reason = resume_human_review(
        review_id=review["review_id"],
        thread_id=thread_id,
        decision="override",
        reviewer_id="rev-override-1",
        reason="   ",
        graph=graph,
        db_path=db,
    )
    assert missing_reason["ok"] is False
    assert missing_reason["error_code"] == "REASON_REQUIRED"

    resumed = resume_human_review(
        review_id=review["review_id"],
        thread_id=thread_id,
        decision="override",
        reviewer_id="rev-override-1",
        reason="Approved after senior reviewer inspection",
        graph=graph,
        db_path=db,
    )
    assert resumed["ok"] is True
    assert resumed["review"]["ai_recommendation"] == "ready_for_human_review"
    assert resumed["review"]["decision"] == "override"
    assert resumed["workflow_state"]["human_decision"]["decision"] == "override"
    assert resumed["workflow_state"]["human_decision"]["reason"] == "Approved after senior reviewer inspection"


def test_human_review_request_more_information_and_idempotency(
    tmp_path: Path, monkeypatch: Any, offline_llm: None
) -> None:
    del offline_llm
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "hitl_info.db"
    graph = build_claim_graph(checkpointer=MemorySaver())
    thread_id = "hitl-info-1001"

    paused = run_preliminary_assessment(
        claim_id="CLM-1001",
        thread_id=thread_id,
        graph=graph,
        db_path=db,
    )
    first_review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-info-1001",
        db_path=db,
    )
    duplicate_review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-info-1001",
        db_path=db,
    )
    assert first_review["review_id"] == duplicate_review["review_id"]

    resumed = resume_human_review(
        review_id=first_review["review_id"],
        thread_id=thread_id,
        decision="request_more_information",
        reviewer_id="rev-info-1",
        reason="Need clearer windscreen crack photo",
        graph=graph,
        db_path=db,
    )
    assert resumed["ok"] is True
    assert resumed["workflow_state"]["human_decision"]["decision"] == "request_more_information"

    second_decision = resume_human_review(
        review_id=first_review["review_id"],
        thread_id=thread_id,
        decision="approve",
        reviewer_id="rev-info-2",
        graph=graph,
        db_path=db,
    )
    assert second_decision["ok"] is False
    assert second_decision["error_code"] == "REVIEW_ALREADY_COMPLETED"
