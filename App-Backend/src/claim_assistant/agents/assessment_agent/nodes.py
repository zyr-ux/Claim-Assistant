from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from claim_assistant.agents.assessment_agent.state import ClaimAssessmentState
from claim_assistant.agents.orchestrator_agent.prompts import ORCHESTRATOR_SYSTEM_PROMPT
from claim_assistant.agents.react_loop import (
    collect_tool_tracking_updates,
    extract_chunks_and_citations_from_messages,
    parse_tool_message_content,
    should_continue_tools,
)
from claim_assistant.config.settings import GEMINI_CHAT_MODEL
from claim_assistant.rag.answer_generator import extract_text_content, format_context
from claim_assistant.rag.citations import filter_citations_by_answer
from claim_assistant.retrieval.retriever import hybrid_retrieve
from claim_assistant.tools.tool_nodes import (
    tool_calculate_repair_estimate,
    tool_get_claim_details,
    tool_lookup_policy_coverage,
)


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
            "context_text": format_context(chunks),
            "results": chunks,
        }

    return [
        tool_get_claim_details,
        tool_lookup_policy_coverage,
        tool_calculate_repair_estimate,
        tool_search_knowledge,
    ]


def prepare_assessment_chat_node(state: ClaimAssessmentState) -> dict[str, Any]:
    system_prompt = state.get("system_prompt") or ORCHESTRATOR_SYSTEM_PROMPT
    claim_id = state["claim_id"]
    user_prompt = (
        f"Assess motor insurance claim '{claim_id}'. "
        "Use the available tools to fetch the claim details, check policy coverage, "
        "search relevant policy/SOP documents, and calculate the repair estimate if the claim exists. "
        "Then provide a concise, cited assessment summary."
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
    llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)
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
    prev_len = len(current_messages)
    tool_result = tool_node.invoke({"messages": current_messages})
    new_tool_messages: list[BaseMessage] = tool_result.get("messages", [])
    updated_messages = current_messages + new_tool_messages

    tracking = collect_tool_tracking_updates(
        messages=updated_messages,
        prev_step_count=int(state.get("step_count", 0)),
        prev_errors=int(state.get("consecutive_tool_errors", 0)),
        prev_seen_calls=list(state.get("seen_tool_calls", [])),
    )

    updates: dict[str, Any] = {
        "lc_messages": updated_messages,
        "step_count": tracking["step_count"],
        "consecutive_tool_errors": tracking["consecutive_tool_errors"],
        "seen_tool_calls": tracking["seen_tool_calls"],
    }

    events: list[str] = []
    claim = state.get("claim")
    policy_check = state.get("policy_check")
    estimate = state.get("estimate")
    error = state.get("error")
    recommendation = state.get("recommendation", "")

    for msg in updated_messages[prev_len:]:
        if not isinstance(msg, ToolMessage):
            continue
        payload = parse_tool_message_content(msg.content)
        if not isinstance(payload, dict):
            continue
        if msg.name == "tool_get_claim_details":
            if not payload.get("ok"):
                error = str(payload.get("error_code", "CLAIM_NOT_FOUND"))
                recommendation = "claim_not_found"
                events.append("failed:claim_not_found")
            else:
                claim = payload
                error = None
                events.append("claim_loaded")
        elif msg.name == "tool_lookup_policy_coverage":
            policy_check = payload
            events.append("policy_checked")
        elif msg.name == "tool_search_knowledge":
            events.append("evidence_retrieved")
        elif msg.name == "tool_calculate_repair_estimate":
            estimate = payload
            events.append("estimate_calculated")

    updates["claim"] = claim
    updates["policy_check"] = policy_check
    updates["estimate"] = estimate
    updates["error"] = error
    updates["recommendation"] = recommendation
    updates["events"] = events
    return updates


def route_assessment_tools(state: ClaimAssessmentState) -> str:
    if state.get("error") == "CLAIM_NOT_FOUND":
        return "done"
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
    llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)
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
    if state.get("error") == "CLAIM_NOT_FOUND":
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
    elif coverage_result == "needs_review":
        recommendation = "needs_review"
    else:
        recommendation = "approve"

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
