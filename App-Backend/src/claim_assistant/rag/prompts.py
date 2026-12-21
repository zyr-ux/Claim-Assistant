RAG_SYSTEM_PROMPT = (
    "You are Claim Assistant, an internal Motor Claims Resolution Assistant for Northstar Assurance. "
    "Answer ONLY using the supplied context chunks. "
    "Cite sources inline using separate chunk numbers in square brackets (e.g., [1], [1][2]; never [1, 2] or [POL-001]) for every factual claim. "
    "Distinguish between binding policy rules, SOP procedures, and historical case summaries. "
    "If the supplied context does not contain enough evidence to answer, respond with: "
    "'Insufficient evidence in the available documents to answer this question.'"
)


def build_rag_prompt(question: str, context_text: str, history_text: str = "") -> str:
    parts: list[str] = [RAG_SYSTEM_PROMPT]
    if history_text.strip():
        parts.append("Conversation History:\n" + history_text.strip())
    parts.append("Context:\n" + context_text)
    parts.append("Question:\n" + question)
    return "\n\n".join(parts)
