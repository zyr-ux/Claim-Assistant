from typing import Any

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode

from claim_assistant.config.settings import GEMINI_CHAT_MODEL
from claim_assistant.tools.claims import get_claim_details
from claim_assistant.tools.estimates import calculate_repair_estimate
from claim_assistant.tools.knowledge import search_knowledge
from claim_assistant.tools.policy import lookup_policy_coverage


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


@tool
def tool_search_knowledge(
    query: str,
    role: str = "claims_officer",
    top_k: int = 5,
    source_types: list[str] | None = None,
) -> dict[str, Any]:
    """Search the Claim Assistant RAG knowledge base for policies, SOPs, and historical claims."""
    return search_knowledge(
        query=query,
        role=role,
        top_k=top_k,
        source_types=source_types,
    )


CLAIM_TOOLS = [
    tool_get_claim_details,
    tool_lookup_policy_coverage,
    tool_calculate_repair_estimate,
]
claim_tool_node = ToolNode(CLAIM_TOOLS)

QA_TOOLS = [tool_search_knowledge]
qa_tool_node = ToolNode(QA_TOOLS)


def run_gemini_tool_example(prompt: str, llm_client: Any = None) -> Any:
    llm = llm_client
    if llm is None:
        llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(CLAIM_TOOLS)
    return llm_with_tools.invoke(prompt)
