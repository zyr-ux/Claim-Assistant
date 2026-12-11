from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from knowledge_hub.config.settings import GEMINI_CHAT_MODEL
from knowledge_hub.rag.answer_generator import format_context


def analyze_policy_findings(
    claim: dict[str, Any],
    policy_check: dict[str, Any],
    rag_chunks: list[dict[str, Any]] | None = None,
    llm_client: Any = None,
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
        context_text = format_context(rag_chunks)
        prompt = (
            f"You are a motor insurance policy specialist. "
            f"Claim damage_type={claim.get('damage_type')}, policy_type={policy_check.get('policy_type')}, "
            f"deterministic_check={coverage_result} ({explanation}). "
            f"Using ONLY the context below, write a concise 2-sentence policy finding with document_id citations.\n\n"
            f"Context:\n{context_text}"
        )
        response = llm.invoke(prompt)
        finding = str(getattr(response, "content", response))

    return {
        "specialist": "policy_specialist",
        "coverage_result": coverage_result,
        "rule_ids": rule_ids,
        "document_id": document_id,
        "finding": finding,
    }
