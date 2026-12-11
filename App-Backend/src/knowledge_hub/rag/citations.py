from typing import Any

from knowledge_hub.schemas.assessment import Citation


def extract_citations(chunks: list[dict[str, Any]]) -> list[Citation]:
    citations: list[Citation] = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        text = str(chunk.get("text", ""))
        snippet = text[:200]
        if len(text) > 200:
            snippet = snippet + "..."

        page_val = meta.get("page")
        page: int | None = None
        if isinstance(page_val, int):
            page = page_val

        section_val = meta.get("section")
        section: str | None = None
        if section_val is not None:
            section = str(section_val)

        citations.append(
            Citation(
                document_id=str(meta.get("document_id", "unknown")),
                title=str(meta.get("title", "Untitled")),
                source_type=str(meta.get("source_type", "unknown")),
                section=section,
                page=page,
                snippet=snippet,
            )
        )
    return citations
