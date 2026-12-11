from pathlib import Path
from typing import Any

from langgraph.types import Command

from knowledge_hub.repositories.audit_repository import append_audit_event
from knowledge_hub.repositories.review_repository import create_review_request, update_review_decision
from knowledge_hub.agents.assessment_agent.assessment_graph import build_claim_graph


def run_preliminary_assessment(
    claim_id: str,
    thread_id: str,
    role: str = "claims_officer",
    max_steps: int = 10,
    graph: Any = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    compiled = graph
    if compiled is None:
        compiled = build_claim_graph()

    initial_state = {
        "claim_id": claim_id,
        "role": role,
        "step_count": 0,
        "max_steps": max_steps,
        "claim": None,
        "policy_check": None,
        "estimate": None,
        "policy_findings": None,
        "evidence_findings": None,
        "recommendation": "",
        "summary": "",
        "citations": [],
        "human_decision": None,
        "events": [],
        "error": None,
    }
    config = {"configurable": {"thread_id": thread_id}}
    result = compiled.invoke(initial_state, config=config)

    append_audit_event(
        case_id=claim_id,
        event_type="preliminary_assessment",
        actor=role,
        details={"thread_id": thread_id, "recommendation": result.get("recommendation", "")},
        db_path=db_path,
    )
    return result


def submit_for_human_review(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    db_path: Path | None = None,
) -> dict[str, Any]:
    review = create_review_request(
        claim_id=claim_id,
        thread_id=thread_id,
        ai_recommendation=ai_recommendation,
        summary=summary,
        idempotency_key=idempotency_key,
        db_path=db_path,
    )
    append_audit_event(
        case_id=claim_id,
        event_type="review_requested",
        actor="system",
        details={"review_id": review.get("review_id"), "thread_id": thread_id},
        db_path=db_path,
    )
    return review


def resume_human_review(
    review_id: str,
    thread_id: str,
    decision: str,
    reviewer_id: str,
    reason: str | None = None,
    graph: Any = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    if decision == "override" and (reason is None or not reason.strip()):
        return {"ok": False, "error_code": "REASON_REQUIRED", "message": "Override requires a reason"}

    updated_review = update_review_decision(
        review_id=review_id,
        decision=decision,
        reviewer_id=reviewer_id,
        reason=reason,
        db_path=db_path,
    )
    if updated_review is None:
        return {"ok": False, "error_code": "REVIEW_NOT_FOUND"}

    compiled = graph
    if compiled is None:
        compiled = build_claim_graph()

    config = {"configurable": {"thread_id": thread_id}}
    resumed_state = compiled.invoke(
        Command(resume={"decision": decision, "reviewer_id": reviewer_id, "reason": reason}),
        config=config,
    )
    append_audit_event(
        case_id=str(updated_review["claim_id"]),
        event_type="review_decision",
        actor=reviewer_id,
        details={"review_id": review_id, "decision": decision, "reason": reason},
        db_path=db_path,
    )
    return {
        "ok": True,
        "review": updated_review,
        "workflow_state": resumed_state,
    }
