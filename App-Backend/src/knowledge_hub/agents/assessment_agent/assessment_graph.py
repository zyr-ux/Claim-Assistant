from typing import Any, cast

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from knowledge_hub.agents.assessment_agent.routing import route_after_assessment, route_after_load
from knowledge_hub.agents.assessment_agent.state import ClaimAssessmentState
from knowledge_hub.config.settings import GEMINI_CHAT_MODEL
from knowledge_hub.rag.answer_generator import extract_text_content, format_context

_DEFAULT_CHECKPOINTER = MemorySaver()


def analyze_policy_findings(
    claim: dict[str, Any],
    policy_check: dict[str, Any],
    rag_chunks: list[dict[str, Any]] | None = None,
    llm_client: Any = None,
    citation_start_index: int = 1,
) -> dict[str, Any]:
    coverage_result = str(policy_check.get("coverage_result", "needs_review"))
    rule_ids = policy_check.get("rule_ids", [])
    explanation = str(policy_check.get("explanation", ""))
    document_id = str(policy_check.get("document_id", "POL-001"))

    finding = f"Policy {claim.get('policy_number')} ({document_id}): {explanation}"
    if rag_chunks:
        llm = llm_client
        if llm is None:
            llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)
        context_text = format_context(rag_chunks, start_index=citation_start_index)
        prompt = (
            f"You are a motor insurance policy specialist. "
            f"Claim damage_type={claim.get('damage_type')}, policy_type={policy_check.get('policy_type')}, "
            f"deterministic_check={coverage_result} ({explanation}). "
            "Using ONLY the context below, write a concise 2-sentence policy finding and cite sources inline "
            "using the chunk number in square brackets (e.g., [1], [2]).\n\n"
            f"Context:\n{context_text}"
        )
        response = llm.invoke(prompt)
        finding = extract_text_content(getattr(response, "content", response))

    return {
        "specialist": "policy_specialist",
        "coverage_result": coverage_result,
        "rule_ids": rule_ids,
        "document_id": document_id,
        "finding": finding,
    }


def analyze_evidence_findings(
    claim: dict[str, Any],
    rag_chunks: list[dict[str, Any]] | None = None,
    llm_client: Any = None,
    citation_start_index: int = 1,
) -> dict[str, Any]:
    present = claim.get("evidence_present", [])
    missing = claim.get("evidence_missing", [])

    if missing:
        status = "incomplete"
        finding = f"Missing mandatory evidence items: {', '.join(missing)}."
    else:
        status = "complete"
        finding = f"All recorded evidence items present ({len(present)} items)."

    if rag_chunks:
        llm = llm_client
        if llm is None:
            llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)
        context_text = format_context(rag_chunks, start_index=citation_start_index)
        prompt = (
            f"You are a motor claims evidence specialist. "
            f"Damage={claim.get('damage_type')}, present={present}, missing={missing}. "
            "Using ONLY the SOP context below, write a concise 2-sentence evidence finding and cite sources inline "
            "using the chunk number in square brackets (e.g., [1], [2]).\n\n"
            f"Context:\n{context_text}"
        )
        response = llm.invoke(prompt)
        finding = extract_text_content(getattr(response, "content", response))

    return {
        "specialist": "evidence_specialist",
        "status": status,
        "evidence_present": present,
        "evidence_missing": missing,
        "finding": finding,
    }


def coordinate_assessment(
    claim: dict[str, Any],
    policy_findings: dict[str, Any],
    evidence_findings: dict[str, Any],
    estimate: dict[str, Any] | None,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    coverage_result = str(policy_findings.get("coverage_result", "needs_review"))
    missing_evidence = evidence_findings.get("evidence_missing", [])

    if coverage_result == "not_covered":
        recommendation = "needs_review"
    elif missing_evidence:
        recommendation = "needs_information"
    else:
        recommendation = "ready_for_human_review"

    total_estimate = None
    if estimate and estimate.get("ok"):
        total_estimate = estimate.get("total")

    summary_parts = [
        f"Claim {claim.get('claim_id')} ({claim.get('damage_type')}, {claim.get('severity')}).",
        str(policy_findings.get("finding", "")),
        str(evidence_findings.get("finding", "")),
    ]
    if total_estimate is not None:
        summary_parts.append(f"Indicative repair estimate: INR {total_estimate}.")

    return {
        "recommendation": recommendation,
        "summary": " ".join(summary_parts),
        "citations": citations or [],
    }


def build_claim_graph(checkpointer: MemorySaver | None = None):
    from knowledge_hub.agents.assessment_agent.nodes import (
        calculate_estimate_node,
        check_policy_node,
        human_review_node,
        load_claim_node,
        prepare_assessment_node,
        retrieve_evidence_node,
    )

    graph = StateGraph(cast(Any, ClaimAssessmentState))
    graph.add_node("load_claim", load_claim_node)
    graph.add_node("check_policy", check_policy_node)
    graph.add_node("retrieve_evidence", retrieve_evidence_node)
    graph.add_node("calculate_estimate", calculate_estimate_node)
    graph.add_node("prepare_assessment", prepare_assessment_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "load_claim")
    graph.add_conditional_edges(
        "load_claim",
        route_after_load,
        {
            "check_policy": "check_policy",
            "end_not_found": END,
        },
    )
    graph.add_edge("check_policy", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "calculate_estimate")
    graph.add_edge("calculate_estimate", "prepare_assessment")
    graph.add_conditional_edges(
        "prepare_assessment",
        route_after_assessment,
        {
            "human_review": "human_review",
            "end_complete": END,
        },
    )
    graph.add_edge("human_review", END)

    saver = checkpointer
    if saver is None:
        saver = _DEFAULT_CHECKPOINTER
    return graph.compile(checkpointer=saver)
