from typing import Any

NODE_EVENT_MAP = {
    "load_claim": "claim_loaded",
    "check_policy": "policy_checked",
    "retrieve_evidence": "evidence_retrieved",
    "calculate_estimate": "estimate_calculated",
    "prepare_assessment": "specialists_completed",
    "human_review": "review_required",
}


def map_graph_update_to_event(node_name: str, payload: Any) -> dict[str, Any]:
    if node_name == "__interrupt__" or not isinstance(payload, dict):
        event_name = "review_required"
        if node_name != "__interrupt__":
            event_name = NODE_EVENT_MAP.get(node_name, node_name)
        return {
            "event": event_name,
            "node": node_name,
            "recommendation": None,
            "error": None,
        }

    event_name = NODE_EVENT_MAP.get(node_name, node_name)
    if payload.get("error"):
        event_name = "failed"
    elif node_name == "human_review" and payload.get("human_decision") is not None:
        event_name = "completed"

    return {
        "event": event_name,
        "node": node_name,
        "recommendation": payload.get("recommendation"),
        "error": payload.get("error"),
    }
