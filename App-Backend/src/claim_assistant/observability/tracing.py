from typing import Any

from claim_assistant.rag.citations import extract_citations


def citation_only_fallback(question: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    if not chunks:
        return {
            "question": question,
            "answer": "Insufficient evidence in the supplied documents to answer this question.",
            "citations": [],
            "fallback_used": True,
        }

    citations = extract_citations(chunks)
    citation_dicts: list[dict[str, Any]] = []
    doc_ids: list[str] = []
    for citation in citations:
        citation_dicts.append(citation.model_dump())
        if citation.document_id not in doc_ids:
            doc_ids.append(citation.document_id)

    return {
        "question": question,
        "answer": f"LLM unavailable. Relevant supporting sources: {', '.join(doc_ids)}.",
        "citations": citation_dicts,
        "fallback_used": True,
    }
