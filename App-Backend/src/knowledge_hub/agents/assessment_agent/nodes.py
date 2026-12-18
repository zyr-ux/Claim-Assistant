from typing import Any

from langgraph.types import interrupt

from knowledge_hub.agents.assessment_agent.assessment_graph import (
    analyze_evidence_findings,
    analyze_policy_findings,
    coordinate_assessment,
)
from knowledge_hub.rag.citations import extract_citations
from knowledge_hub.retrieval.retriever import hybrid_retrieve
from knowledge_hub.tools.claims import get_claim_details
from knowledge_hub.tools.estimates import calculate_repair_estimate
from knowledge_hub.tools.policy import lookup_policy_coverage
from knowledge_hub.agents.assessment_agent.state import ClaimAssessmentState


def load_claim_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim_id = state["claim_id"]
    result = get_claim_details(claim_id=claim_id)
    if not result.get("ok"):
        return {
            "claim": None,
            "error": str(result.get("error_code", "CLAIM_NOT_FOUND")),
            "recommendation": "claim_not_found",
            "step_count": state.get("step_count", 0) + 1,
            "events": ["failed:claim_not_found"],
        }
    return {
        "claim": result,
        "error": None,
        "step_count": state.get("step_count", 0) + 1,
        "events": ["claim_loaded"],
    }


def check_policy_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim = state.get("claim") or {}
    role = state.get("role", "claims_officer")
    policy_check = lookup_policy_coverage(
        policy_number=str(claim.get("policy_number", "")),
        incident_date=str(claim.get("incident_date", "")),
        damage_type=str(claim.get("damage_type", "")),
    )
    policy_query = f"{policy_check.get('policy_type', '')} {claim.get('damage_type', '')} coverage exclusions"
    policy_chunks = hybrid_retrieve(
        query=policy_query,
        role=role,
        top_k=3,
        source_types=["policy"],
    )
    existing_citations = list(state.get("citations", []))
    start_index = len(existing_citations) + 1
    policy_findings = analyze_policy_findings(
        claim=claim,
        policy_check=policy_check,
        rag_chunks=policy_chunks,
        citation_start_index=start_index,
    )
    for citation in extract_citations(policy_chunks, start_index=start_index):
        existing_citations.append(citation.model_dump())

    return {
        "policy_check": policy_check,
        "policy_findings": policy_findings,
        "citations": existing_citations,
        "step_count": state.get("step_count", 0) + 1,
        "events": ["policy_checked"],
    }


def retrieve_evidence_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim = state.get("claim") or {}
    role = state.get("role", "claims_officer")
    sop_query = f"{claim.get('damage_type', '')} required evidence SOP"
    sop_chunks = hybrid_retrieve(
        query=sop_query,
        role=role,
        top_k=3,
        source_types=["sop"],
    )
    existing_citations = list(state.get("citations", []))
    start_index = len(existing_citations) + 1
    evidence_findings = analyze_evidence_findings(
        claim=claim,
        rag_chunks=sop_chunks,
        citation_start_index=start_index,
    )
    for citation in extract_citations(sop_chunks, start_index=start_index):
        existing_citations.append(citation.model_dump())

    return {
        "evidence_findings": evidence_findings,
        "citations": existing_citations,
        "step_count": state.get("step_count", 0) + 1,
        "events": ["evidence_retrieved"],
    }


def calculate_estimate_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim = state.get("claim") or {}
    estimate = calculate_repair_estimate(
        damage_type=str(claim.get("damage_type", "")),
        vehicle_type=str(claim.get("vehicle_type", "")),
        severity=str(claim.get("severity", "")),
    )
    return {
        "estimate": estimate,
        "step_count": state.get("step_count", 0) + 1,
        "events": ["estimate_calculated"],
    }


def prepare_assessment_node(state: ClaimAssessmentState) -> dict[str, Any]:
    claim = state.get("claim") or {}
    policy_findings = state.get("policy_findings") or {}
    evidence_findings = state.get("evidence_findings") or {}
    estimate = state.get("estimate")
    coordinated = coordinate_assessment(
        claim=claim,
        policy_findings=policy_findings,
        evidence_findings=evidence_findings,
        estimate=estimate,
        citations=state.get("citations", []),
    )
    return {
        "recommendation": coordinated["recommendation"],
        "summary": coordinated["summary"],
        "step_count": state.get("step_count", 0) + 1,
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
