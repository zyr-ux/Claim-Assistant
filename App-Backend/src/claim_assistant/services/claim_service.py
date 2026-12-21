from collections.abc import Iterator
from pathlib import Path
from typing import Any

from claim_assistant.agents.assessment_agent.assessment_graph import build_claim_graph
from claim_assistant.agents.assessment_agent.review_flow import build_assessment_config, run_preliminary_assessment
from claim_assistant.agents.assessment_agent.state import build_initial_claim_state
from claim_assistant.config.logging_config import get_logger
from claim_assistant.observability.progress_events import map_graph_update_to_event
from claim_assistant.repositories.audit_repository import append_audit_event
from claim_assistant.repositories.claims_repository import load_all_claims
from claim_assistant.tools.claims import get_claim_details

logger = get_logger(__name__)


def list_all_claims(seed_dir: Path | None = None) -> list[dict[str, Any]]:
    claims = load_all_claims(seed_dir=seed_dir)
    items: list[dict[str, Any]] = []
    for claim in claims:
        items.append(claim.model_dump())
    return items


def fetch_claim_details(claim_id: str, seed_dir: Path | None = None) -> dict[str, Any]:
    return get_claim_details(claim_id=claim_id, seed_dir=seed_dir)


def assess_claim(
    claim_id: str,
    thread_id: str,
    role: str = "claims_officer",
    max_steps: int = 10,
    graph: Any = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    if not claim_id.strip():
        return {"ok": False, "error_code": "INVALID_INPUT", "message": "claim_id must be non-empty"}
    if not thread_id.strip():
        return {"ok": False, "error_code": "INVALID_INPUT", "message": "thread_id must be non-empty"}

    result = run_preliminary_assessment(
        claim_id=claim_id.strip(),
        thread_id=thread_id.strip(),
        role=role,
        max_steps=max_steps,
        graph=graph,
        db_path=db_path,
    )
    if result.get("error"):
        result["ok"] = False
    else:
        result["ok"] = True
    return result


def stream_claim_assessment(
    claim_id: str,
    thread_id: str,
    role: str = "claims_officer",
    max_steps: int = 10,
    graph: Any = None,
    db_path: Path | None = None,
) -> Iterator[dict[str, Any]]:
    if not claim_id.strip() or not thread_id.strip():
        yield {"event": "failed", "error_code": "INVALID_INPUT", "message": "claim_id and thread_id are required"}
        return

    cleaned_claim_id = claim_id.strip()
    cleaned_thread_id = thread_id.strip()
    initial_state = build_initial_claim_state(
        claim_id=cleaned_claim_id,
        role=role,
        max_steps=max_steps,
    )
    config = build_assessment_config(max_steps)
    assessment_id = config["configurable"]["thread_id"]
    final_recommendation = ""
    review_event = None

    try:
        if graph is not None:
            compiled = graph
        else:
            compiled = build_claim_graph(db_path=db_path)
        for update in compiled.stream(initial_state, config=config, stream_mode="updates"):
            for node_name, payload in update.items():
                if node_name in ("prepare_assessment_chat", "assessment_agent", "force_finalize"):
                    continue
                event_info = map_graph_update_to_event(node_name, payload)
                if isinstance(payload, dict):
                    if payload.get("recommendation"):
                        final_recommendation = str(payload["recommendation"])
                    event_info["update"] = payload
                else:
                    event_info["update"] = {"status": event_info["event"]}
                if node_name == "__interrupt__":
                    event_info["update"]["assessment_id"] = assessment_id
                    review_event = event_info
                else:
                    yield event_info

        append_audit_event(
            case_id=cleaned_claim_id,
            event_type="preliminary_assessment",
            actor=role,
            details={
                "thread_id": cleaned_thread_id,
                "assessment_id": assessment_id,
                "recommendation": final_recommendation,
            },
            db_path=db_path,
        )
        if review_event is not None:
            yield review_event
    except Exception as exc:
        logger.warning("assessment_stream_failed error=%s", type(exc).__name__)
        yield {
            "event": "failed",
            "error_code": "ASSESSMENT_ERROR",
            "error": "The preliminary assessment could not be completed.",
        }
