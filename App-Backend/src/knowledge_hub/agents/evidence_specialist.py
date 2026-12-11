from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from knowledge_hub.config.settings import GEMINI_CHAT_MODEL
from knowledge_hub.rag.answer_generator import format_context


def analyze_evidence_findings(
    claim: dict[str, Any],
    rag_chunks: list[dict[str, Any]] | None = None,
    llm_client: Any = None,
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
        context_text = format_context(rag_chunks)
        prompt = (
            f"You are a motor claims evidence specialist. "
            f"Damage={claim.get('damage_type')}, present={present}, missing={missing}. "
            "Using ONLY the SOP context below, write a concise 2-sentence evidence finding "
            "with document_id citations.\n\n"
            f"Context:\n{context_text}"
        )
        response = llm.invoke(prompt)
        finding = str(getattr(response, "content", response))

    return {
        "specialist": "evidence_specialist",
        "status": status,
        "evidence_present": present,
        "evidence_missing": missing,
        "finding": finding,
    }
