from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from knowledge_hub.config.settings import GEMINI_CHAT_MODEL
from knowledge_hub.rag.citations import extract_citations
from knowledge_hub.rag.prompts import build_rag_prompt
from knowledge_hub.schemas.assessment import Citation


def format_context(chunks: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        doc_id = meta.get("document_id", "unknown")
        source_type = meta.get("source_type", "unknown")
        title = meta.get("title", "Untitled")
        header = f"[{doc_id} | {source_type} | {title}]"
        blocks.append(header + "\n" + str(chunk.get("text", "")))
    return "\n\n---\n\n".join(blocks)


def generate_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    history_text: str = "",
    llm_client: Any = None,
) -> tuple[str, list[Citation]]:
    if not chunks:
        return "Insufficient evidence in the available documents to answer this question.", []

    context_text = format_context(chunks)
    prompt = build_rag_prompt(question=question, context_text=context_text, history_text=history_text)

    llm = llm_client
    if llm is None:
        llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)

    response = llm.invoke(prompt)
    answer_text = str(getattr(response, "content", response))
    citations = extract_citations(chunks)
    return answer_text, citations
