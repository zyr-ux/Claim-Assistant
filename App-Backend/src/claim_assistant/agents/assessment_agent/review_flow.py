from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.types import Command, Interrupt, StateSnapshot

from claim_assistant.agents.assessment_agent.assessment_graph import build_claim_graph
from claim_assistant.agents.assessment_agent.state import build_initial_claim_state
from claim_assistant.config.logging_config import get_logger
from claim_assistant.repositories.audit_repository import append_audit_event, find_assessment_run
from claim_assistant.repositories.review_repository import (
    check_review_retry,
    complete_review,
    create_review_request,
    get_review_by_id,
    get_review_by_key,
    record_review_decision,
)

logger = get_logger(__name__)


def build_assessment_config(max_steps: int, *, thread_id: str | None = None) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id or f"assessment-{uuid4()}"},
        "recursion_limit": max_steps * 2 + 10,
    }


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
        compiled = build_claim_graph(db_path=db_path)

    initial_state = build_initial_claim_state(
        claim_id=claim_id,
        role=role,
        max_steps=max_steps,
    )
    config = build_assessment_config(max_steps)
    result = compiled.invoke(initial_state, config=config)

    assessment_id = config["configurable"]["thread_id"]
    append_audit_event(
        case_id=claim_id,
        event_type="preliminary_assessment",
        actor=role,
        details={
            "thread_id": thread_id,
            "assessment_id": assessment_id,
            "recommendation": result.get("recommendation", ""),
        },
        db_path=db_path,
    )
    return {**result, "assessment_id": assessment_id}


def submit_for_human_review(
    claim_id: str,
    thread_id: str,
    ai_recommendation: str,
    summary: str,
    idempotency_key: str,
    actor: str = "system",
    db_path: Path | None = None,
    *,
    assessment_id: str | None = None,
    graph: Any = None,
) -> dict[str, Any]:
    existing = get_review_by_key(idempotency_key, db_path)
    if existing is not None:
        return check_review_retry(existing, claim_id, thread_id, ai_recommendation, summary, assessment_id)

    run_id = find_assessment_run(claim_id, thread_id, assessment_id, db_path)
    if run_id is None and assessment_id is None:
        run_id = thread_id
    if graph is not None:
        compiled = graph
    else:
        compiled = build_claim_graph(db_path=db_path)
    if run_id is not None:
        snapshot = compiled.get_state({"configurable": {"thread_id": run_id}})
    else:
        snapshot = None
    pending = _review_interrupt(snapshot, claim_id)
    if pending is None or snapshot is None or (
        pending.value.get("recommendation"), pending.value.get("summary")
    ) != (ai_recommendation, summary):
        return {
            "ok": False,
            "error_code": "ASSESSMENT_NOT_REVIEWABLE",
            "message": "Submit a matching preliminary assessment that is waiting for review.",
        }

    return create_review_request(
        claim_id=claim_id,
        thread_id=thread_id,
        ai_recommendation=pending.value["recommendation"],
        summary=pending.value["summary"],
        idempotency_key=idempotency_key,
        db_path=db_path,
        assessment_id=run_id,
        checkpoint_id=snapshot.config["configurable"]["checkpoint_id"],
        interrupt_id=pending.id,
        actor=actor,
    )


def _review_interrupt(snapshot: StateSnapshot | None, claim_id: str) -> Interrupt | None:
    if snapshot is not None and snapshot.next == ("human_review",) and snapshot.values.get("claim_id") == claim_id:
        for pending in snapshot.interrupts:
            if isinstance(pending.value, dict) and pending.value.get("claim_id") == claim_id:
                return pending
    return None


def resume_human_review(
    review_id: str,
    thread_id: str | None,
    decision: str,
    reviewer_id: str,
    reason: str | None = None,
    graph: Any = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    existing = get_review_by_id(review_id=review_id, db_path=db_path)
    if existing is None:
        return {"ok": False, "error_code": "REVIEW_NOT_FOUND"}
    if str(existing["status"]) != "pending":
        return {
            "ok": False,
            "error_code": "REVIEW_ALREADY_COMPLETED",
            "message": "Review decision has already been recorded",
        }

    run_id = existing["assessment_id"]
    checkpoint_id = existing["checkpoint_id"]
    interrupt_id = existing["interrupt_id"]
    if not (run_id and checkpoint_id and interrupt_id) or (thread_id and thread_id != existing["thread_id"]):
        return {
            "ok": False,
            "error_code": "ASSESSMENT_NOT_REVIEWABLE",
            "message": "This review is not linked to a matching assessment run. Run and submit a new assessment.",
        }

    if graph is not None:
        compiled = graph
    else:
        compiled = build_claim_graph(db_path=db_path)
    resume_config = {"configurable": {"thread_id": run_id, "checkpoint_id": checkpoint_id}}
    stored_decision = {"decision": decision, "reviewer_id": reviewer_id, "reason": reason}
    if existing["decision"] is None:
        snapshot = compiled.get_state(resume_config)
        pending = _review_interrupt(snapshot, existing["claim_id"])
        if pending is None or pending.id != interrupt_id:
            return {
                "ok": False,
                "error_code": "ASSESSMENT_NOT_REVIEWABLE",
                "message": "The assessment checkpoint is no longer available.",
            }
        existing = record_review_decision(review_id, decision, reviewer_id, reason, db_path)
        if existing is None:
            existing = get_review_by_id(review_id, db_path)
    has_decision_mismatch = False
    for key, value in stored_decision.items():
        if existing is None or existing[key] != value:
            has_decision_mismatch = True
            break
    if existing is None or has_decision_mismatch:
        return {
            "ok": False,
            "error_code": "REVIEW_ALREADY_COMPLETED",
            "message": "A different review decision has already been recorded.",
        }

    try:
        latest = compiled.get_state({"configurable": {"thread_id": run_id}})
        resumed_state = latest.values
        if resumed_state.get("human_decision") != stored_decision:
            resumed_state = compiled.invoke(Command(resume={interrupt_id: stored_decision}), config=resume_config)
        if resumed_state.get("human_decision") != stored_decision:
            raise RuntimeError("The assessment did not record the saved decision.")
        updated_review = complete_review(review_id, db_path)
    except Exception as exc:
        logger.warning("review_resume_failed review_id=%s error=%s", review_id, type(exc).__name__)
        return {
            "ok": False,
            "error_code": "REVIEW_RESUME_FAILED",
            "message": "The decision was saved but review finalization did not finish. Retry the same decision.",
        }
    return {
        "ok": True,
        "review": updated_review,
        "workflow_state": resumed_state,
    }
