from claim_assistant.agents.assessment_agent.state import ClaimAssessmentState


def route_after_load(state: ClaimAssessmentState) -> str:
    if state.get("error") or state.get("claim") is None:
        return "finalize"
    return "check_policy"


def route_after_assessment(state: ClaimAssessmentState) -> str:
    recommendation = state.get("recommendation", "")
    if recommendation in {"approve", "reject", "needs_review", "request_more_information"}:
        return "human_review"
    return "end_complete"
