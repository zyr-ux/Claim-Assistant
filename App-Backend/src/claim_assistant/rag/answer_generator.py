from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel, Field

from claim_assistant.config.genai import build_chat_model
from claim_assistant.rag.citations import extract_citations, filter_citations_by_answer
from claim_assistant.rag.prompts import build_rag_prompt
from claim_assistant.schemas.assessment import Citation


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Grounded answer citing document IDs like [POL-001].")
    cited_document_ids: list[str] = Field(
        default_factory=list,
        description="List of document IDs actually cited in the answer.",
    )


def format_context(chunks: list[dict[str, Any]], start_index: int = 1) -> str:
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start_index):
        meta = chunk.get("metadata", {})
        doc_id = meta.get("document_id", "unknown")
        source_type = meta.get("source_type", "unknown")
        title = meta.get("title", "Untitled")
        header_parts = [str(doc_id), str(source_type), str(title)]
        if meta.get("section"):
            header_parts.append(str(meta["section"]))
        if meta.get("page") is not None:
            header_parts.append(f"Page {meta['page']}")
        header = f"[{index}] [{' | '.join(header_parts)}]"
        blocks.append(header + "\n" + str(chunk.get("text", "")))
    return "\n\n---\n\n".join(blocks)


def extract_text_content(content: Any) -> str:
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def generate_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    history_text: str = "",
    llm_client: Any = None,
    *,
    request_hook: Callable[[httpx.Request], None] | None = None,
) -> tuple[str, list[Citation]]:
    if not chunks:
        return "Insufficient evidence in the available documents to answer this question.", []

    context_text = format_context(chunks)
    prompt = build_rag_prompt(question=question, context_text=context_text, history_text=history_text)

    llm = llm_client
    if llm is None:
        llm = build_chat_model(request_hook=request_hook) if request_hook else build_chat_model()

    if llm_client is None and hasattr(llm, "with_structured_output"):
        structured_llm = llm.with_structured_output(GroundedAnswer, method="json_schema")
        structured_result = structured_llm.invoke(prompt)
        if isinstance(structured_result, GroundedAnswer):
            answer_text = structured_result.answer
        else:
            raw_content = getattr(structured_result, "content", structured_result)
            answer_text = extract_text_content(raw_content)
    else:
        response = llm.invoke(prompt)
        raw_content = getattr(response, "content", response)
        answer_text = extract_text_content(raw_content)
    answer_text, citations = filter_citations_by_answer(answer_text, extract_citations(chunks))
    return answer_text, citations
