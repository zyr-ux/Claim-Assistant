import json
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from claim_assistant.agents.assessment_agent.state import ClaimAssessmentState
from claim_assistant.agents.orchestrator_agent.prompts import ORCHESTRATOR_SYSTEM_PROMPT
from claim_assistant.agents.react_loop import (
    collect_tool_tracking_updates,
    extract_chunks_and_citations_from_messages,
    number_search_messages,
    should_continue_tools,
)
from claim_assistant.config.genai import build_chat_model
from claim_assistant.rag.answer_generator import extract_text_content
from claim_assistant.rag.citations import filter_citations_by_answer
from claim_assistant.retrieval.retriever import hybrid_retrieve
from claim_assistant.tools.claims import get_claim_details
from claim_assistant.tools.estimates import calculate_repair_estimate
from claim_assistant.tools.policy import lookup_policy_coverage


def _build_assessment_tools(role: str) -> list[Any]:
    # Bind role from trusted state so the LLM cannot override access control
    @tool
    def tool_search_knowledge(
        query: str,
        top_k: int = 3,
        source_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search policies, SOPs, and historical claims in the Claim Assistant RAG knowledge base."""
        chunks = hybrid_retrieve(
            query=query,
            role=role,
            top_k=top_k,
            source_types=source_types,
        )
        if not chunks:
            return {
                "ok": True,
                "count": 0,
                "context_text": "No relevant documents found.",
                "results": [],
            }
        return {
            "ok": True,
            "count": len(chunks),
            "results": chunks,
        }

    return [tool_search_knowledge]


def load_claim_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim = get_claim_details(state["claim_id"])
    if not claim["ok"]:
        return {"error": claim["error_code"], "events": ["failed:claim_not_found"]}
    return {"claim": claim, "events": ["claim_loaded"]}


def check_policy_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim = state["claim"]
    assert claim is not None
    policy = lookup_policy_coverage(claim["policy_number"], claim["incident_date"], claim["damage_type"])
    return {"policy_check": policy, "events": ["policy_checked"]}


def calculate_estimate_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim = state["claim"]
    assert claim is not None
    estimate = calculate_repair_estimate(claim["damage_type"], claim["vehicle_type"], claim["severity"])
    return {"estimate": estimate, "events": ["estimate_calculated"]}


def prepare_assessment_chat_node(state: ClaimAssessmentState) -> dict[str, Any]:
    system_prompt = state.get("system_prompt") or ORCHESTRATOR_SYSTEM_PROMPT
    claim_id = state["claim_id"]
    user_prompt = (
        f"Assess motor insurance claim '{claim_id}'. "
        "Use the supplied claim details, policy check, and repair estimate. "
        "Search relevant policy/SOP documents and provide a concise, cited assessment summary.\n"
        + json.dumps({"claim": state["claim"], "policy_check": state["policy_check"], "estimate": state["estimate"]})
    )
    lc_messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    return {
        "lc_messages": lc_messages,
        "step_count": 0,
        "consecutive_tool_errors": 0,
        "seen_tool_calls": [],
    }


def assessment_agent_node(state: ClaimAssessmentState) -> dict[str, Any]:
    llm = build_chat_model()
    tools = _build_assessment_tools(state.get("role", "claims_officer"))
    llm_with_tools = llm.bind_tools(tools)
    current_messages = list(state.get("lc_messages", []))
    response = llm_with_tools.invoke(current_messages)
    current_messages.append(response)
    return {"lc_messages": current_messages}


def assessment_tools_node(state: ClaimAssessmentState) -> dict[str, Any]:
    tools = _build_assessment_tools(state.get("role", "claims_officer"))
    tool_node = ToolNode(tools)
    current_messages = list(state.get("lc_messages", []))
    tool_result = tool_node.invoke({"messages": current_messages})
    new_tool_messages: list[BaseMessage] = tool_result.get("messages", [])
    updated_messages = number_search_messages(current_messages + new_tool_messages, len(current_messages))

    tracking = collect_tool_tracking_updates(
        messages=updated_messages,
        prev_step_count=int(state.get("step_count", 0)),
        prev_errors=int(state.get("consecutive_tool_errors", 0)),
        prev_seen_calls=list(state.get("seen_tool_calls", [])),
    )

    events: list[str] = []
    for message in new_tool_messages:
        if isinstance(message, ToolMessage) and message.name == "tool_search_knowledge" and message.status == "success":
            events.append("evidence_retrieved")
    return {**tracking, "lc_messages": updated_messages, "events": events}


def route_assessment_tools(state: ClaimAssessmentState) -> str:
    return should_continue_tools(
        {
            "messages": state.get("lc_messages", []),
            "step_count": state.get("step_count", 0),
            "max_steps": state.get("max_steps", 10),
            "consecutive_tool_errors": state.get("consecutive_tool_errors", 0),
            "seen_tool_calls": state.get("seen_tool_calls", []),
        },
        default_max_steps=10,
    )


def force_finalize_assessment_node(state: ClaimAssessmentState) -> dict[str, Any]:
    llm = build_chat_model()
    messages = list(state.get("lc_messages", []))
    messages.append(
        HumanMessage(
            content=(
                "Tool limit reached. Provide your final assessment summary now "
                "using only the tool outputs gathered."
            )
        )
    )
    response = llm.invoke(messages)
    messages.append(response)
    return {"lc_messages": messages}


def finalize_assessment_node(state: ClaimAssessmentState) -> dict[str, Any]:
    if state.get("error"):
        return {
            "recommendation": "",
            "summary": f"Claim {state['claim_id']} was not found.",
            "citations": [],
            "events": ["failed:claim_not_found"],
        }

    lc_messages = state.get("lc_messages", [])
    _, citations = extract_chunks_and_citations_from_messages(lc_messages)

    policy_check = state.get("policy_check") or {}
    claim = state.get("claim") or {}
    coverage_result = str(policy_check.get("coverage_result", "needs_review"))
    evidence_present = claim.get("evidence_present", [])
    missing_evidence = claim.get("evidence_missing", [])

    if coverage_result == "not_covered":
        recommendation = "reject"
    elif missing_evidence:
        recommendation = "request_more_information"
    elif coverage_result == "covered":
        recommendation = "approve"
    else:
        recommendation = "needs_review"

    summary = ""
    if lc_messages:
        last_msg = lc_messages[-1]
        summary = extract_text_content(getattr(last_msg, "content", last_msg)).strip()

    if not summary:
        summary = f"Claim {state['claim_id']} preliminary assessment completed ({recommendation})."

    summary, citations = filter_citations_by_answer(summary, citations)

    evidence_findings = {
        "evidence_present": evidence_present,
        "evidence_missing": missing_evidence,
    }

    return {
        "recommendation": recommendation,
        "summary": summary,
        "citations": citations,
        "evidence_findings": evidence_findings,
        "events": ["specialists_completed"],
    }


def human_review_node(state: ClaimAssessmentState) -> dict[str, Any]:
    payload = {
        "claim_id": state["claim_id"],
        "recommendation": state.get("recommendation", ""),
        "summary": state.get("summary", ""),
    }
    decision = interrupt(payload)
    return {
        "human_decision": decision,
        "step_count": state.get("step_count", 0) + 1,
        "events": ["completed"],
    }
