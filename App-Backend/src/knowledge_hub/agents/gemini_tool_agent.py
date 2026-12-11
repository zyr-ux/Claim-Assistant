from typing import Any

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from knowledge_hub.config.settings import GEMINI_CHAT_MODEL
from knowledge_hub.tools.claims import get_claim_details
from knowledge_hub.tools.estimates import calculate_repair_estimate
from knowledge_hub.tools.policy import lookup_policy_coverage


@tool
def tool_get_claim_details(claim_id: str) -> dict[str, Any]:
    """Fetch synthetic motor claim details by claim ID."""
    return get_claim_details(claim_id=claim_id)


@tool
def tool_lookup_policy_coverage(policy_number: str, incident_date: str, damage_type: str) -> dict[str, Any]:
    """Check deterministic policy coverage for a policy number, incident date, and damage type."""
    return lookup_policy_coverage(
        policy_number=policy_number,
        incident_date=incident_date,
        damage_type=damage_type,
    )


@tool
def tool_calculate_repair_estimate(damage_type: str, vehicle_type: str, severity: str) -> dict[str, Any]:
    """Calculate indicative repair estimate from the synthetic rate card."""
    return calculate_repair_estimate(
        damage_type=damage_type,
        vehicle_type=vehicle_type,
        severity=severity,
    )


def run_gemini_tool_example(prompt: str, llm_client: Any = None) -> Any:
    llm = llm_client
    if llm is None:
        llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)
    tools = [tool_get_claim_details, tool_lookup_policy_coverage, tool_calculate_repair_estimate]
    llm_with_tools = llm.bind_tools(tools)
    return llm_with_tools.invoke(prompt)
