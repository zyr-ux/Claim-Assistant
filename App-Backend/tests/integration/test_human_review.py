from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any, cast

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from claim_assistant.agents.assessment_agent import review_flow
from claim_assistant.agents.assessment_agent.assessment_graph import build_claim_graph
from claim_assistant.agents.assessment_agent.review_flow import (
    resume_human_review,
    run_preliminary_assessment,
    submit_for_human_review,
)
from claim_assistant.models import ReviewRequest
from claim_assistant.repositories.audit_repository import get_audit_timeline, insert_audit_event
from claim_assistant.repositories.review_repository import (
    create_review_request,
    get_review_by_id,
    get_review_by_key,
    record_review_decision,
)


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
    assert paused["recommendation"] == "needs_review"
    assert paused["human_decision"] is None

    review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-approve-1001",
        graph=graph,
        db_path=db,
    )
    assert isinstance(review, ReviewRequest)
    resumed = resume_human_review(
        review_id=review.review_id,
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
    assert timeline[2].event_type == "review_decision"


def test_human_review_reject_branch(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "hitl_reject.db"
    graph = build_claim_graph(checkpointer=MemorySaver())
    thread_id = "hitl-reject-1001"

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
        idempotency_key="idem-reject-1001",
        graph=graph,
        db_path=db,
    )

    assert isinstance(review, ReviewRequest)
    invalid_decision = resume_human_review(
        review_id=review.review_id,
        thread_id=thread_id,
        decision="reject",
        reviewer_id="rev-reject-1",
        reason="Rejected after senior reviewer inspection",
        graph=graph,
        db_path=db,
    )
    assert invalid_decision["ok"] is True
    assert invalid_decision["review"].ai_recommendation == "needs_review"
    assert invalid_decision["review"].decision == "reject"
    assert invalid_decision["workflow_state"]["human_decision"]["decision"] == "reject"
    assert invalid_decision["workflow_state"]["human_decision"]["reason"] == "Rejected after senior reviewer inspection"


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
        graph=graph,
        db_path=db,
    )
    duplicate_review = submit_for_human_review(
        claim_id="CLM-1001",
        thread_id=thread_id,
        ai_recommendation=paused["recommendation"],
        summary=paused["summary"],
        idempotency_key="idem-info-1001",
        graph=graph,
        db_path=db,
    )
    assert isinstance(first_review, ReviewRequest)
    assert isinstance(duplicate_review, ReviewRequest)
    assert first_review.review_id == duplicate_review.review_id

    resumed = resume_human_review(
        review_id=first_review.review_id,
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
        review_id=first_review.review_id,
        thread_id=thread_id,
        decision="approve",
        reviewer_id="rev-info-2",
        graph=graph,
        db_path=db,
    )
    assert second_decision["ok"] is False
    assert second_decision["error_code"] == "REVIEW_ALREADY_COMPLETED"


def test_retry_finishes_review_when_checkpoint_resumed_before_final_write(
    tmp_path: Path, monkeypatch: Any, offline_llm: None
) -> None:
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "review_retry.db"
    graph = build_claim_graph(checkpointer=MemorySaver())
    paused = run_preliminary_assessment("CLM-1001", "review-retry", graph=graph, db_path=db)
    review = submit_for_human_review(
        "CLM-1001", "review-retry", paused["recommendation"], paused["summary"], "retry-key",
        db_path=db, graph=graph, assessment_id=paused["assessment_id"],
    )
    assert isinstance(review, ReviewRequest)
    review_id = review.review_id

    def fail_final_write(*_: Any) -> None:
        raise RuntimeError("temporary database failure")

    with monkeypatch.context() as context:
        context.setattr(review_flow, "complete_review", fail_final_write)
        result = resume_human_review(review_id, None, "approve", "reviewer", graph=graph, db_path=db)
    assert result["error_code"] == "REVIEW_RESUME_FAILED"

    other_decision = resume_human_review(review_id, None, "reject", "another-reviewer", graph=graph, db_path=db)
    assert other_decision["error_code"] == "REVIEW_ALREADY_COMPLETED"
    retried = resume_human_review(review_id, None, "approve", "reviewer", graph=graph, db_path=db)
    assert retried["review"].status == "completed"
    assert retried["workflow_state"]["human_decision"]["decision"] == "approve"
    event_types: list[str] = []
    for item in get_audit_timeline("CLM-1001", db):
        event_types.append(item.event_type)
    assert event_types == [
        "preliminary_assessment", "review_requested", "review_decision"
    ]


def test_concurrent_review_writes_record_one_request_and_one_matching_decision(tmp_path: Path) -> None:
    db = tmp_path / "concurrent_reviews.db"
    start = Barrier(2, timeout=5)

    def submit() -> ReviewRequest | dict[str, str | bool]:
        start.wait()
        return create_review_request("CLM-1001", "thread", "needs_review", "summary", "key", db, actor="officer")

    def decide(review_id: str, decision: str) -> ReviewRequest | None:
        start.wait()
        return record_review_decision(review_id, decision, decision, db_path=db)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit)
        second = pool.submit(submit)
        first_review = first.result()
        second_review = second.result()
        assert isinstance(first_review, ReviewRequest)
        assert isinstance(second_review, ReviewRequest)
        review_id = first_review.review_id
        assert second_review.review_id == review_id
        approval = pool.submit(decide, review_id, "approve")
        rejection = pool.submit(decide, review_id, "reject")
        winners: list[ReviewRequest] = []
        for row in (approval.result(), rejection.result()):
            if row is not None:
                winners.append(row)

    assert len(winners) == 1
    requested, decided = get_audit_timeline("CLM-1001", db)
    assert requested.event_type == "review_requested"
    assert decided.event_type == "review_decision"
    assert decided.details["decision"] == winners[0].decision


def test_concurrent_submissions_with_different_keys_share_one_assessment(tmp_path: Path) -> None:
    db = tmp_path / "concurrent_assessment.db"
    start = Barrier(2, timeout=5)

    def submit(key: str) -> ReviewRequest | dict[str, str | bool]:
        start.wait()
        return create_review_request(
            "CLM-1001", "thread", "needs_review", "summary", key, db, assessment_id="run", actor="officer"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, ("first-key", "second-key")))

    assert sum(isinstance(result, ReviewRequest) for result in results) == 1
    assert [result["error_code"] for result in results if isinstance(result, dict)] == ["ASSESSMENT_ALREADY_SUBMITTED"]
    assert [event.event_type for event in get_audit_timeline("CLM-1001", db)] == ["review_requested"]


def test_review_writes_roll_back_when_audit_insert_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "review_rollback.db"
    review = create_review_request("CLM-1001", "thread", "needs_review", "summary", "existing", db)
    assert isinstance(review, ReviewRequest)

    def insert_invalid_audit(
        session: Session, case_id: str, event_type: str, actor: str, details: dict[str, Any]
    ) -> None:
        insert_audit_event(session, case_id, event_type, cast(str, None), details)

    monkeypatch.setattr("claim_assistant.repositories.review_repository.insert_audit_event", insert_invalid_audit)

    with pytest.raises(IntegrityError):
        create_review_request("CLM-1001", "thread", "needs_review", "summary", "new", db, actor="officer")
    with pytest.raises(IntegrityError):
        record_review_decision(review.review_id, "approve", "officer", db_path=db)

    assert get_review_by_key("new", db) is None
    saved_review = get_review_by_id(review.review_id, db)
    assert saved_review is not None
    assert saved_review.decision is None
    assert saved_review.reviewer_id is None
    assert saved_review.updated_at == review.updated_at
    assert get_audit_timeline("CLM-1001", db) == []
