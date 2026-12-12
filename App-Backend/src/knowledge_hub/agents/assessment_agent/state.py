import operator
from typing import Annotated, Any

from typing_extensions import TypedDict


class ClaimAssessmentState(TypedDict):
    claim_id: str
    role: str
    step_count: int
    max_steps: int
    claim: dict[str, Any] | None
    policy_check: dict[str, Any] | None
    estimate: dict[str, Any] | None
    policy_findings: dict[str, Any] | None
    evidence_findings: dict[str, Any] | None
    recommendation: str
    summary: str
    citations: list[dict[str, Any]]
    human_decision: dict[str, Any] | None
    events: Annotated[list[str], operator.add]
    error: str | None


def build_initial_claim_state(
    claim_id: str,
    role: str = "claims_officer",
    max_steps: int = 10,
) -> dict[str, Any]:
    return {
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
