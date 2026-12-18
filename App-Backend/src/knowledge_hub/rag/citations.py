from typing import Any

from knowledge_hub.schemas.assessment import Citation


def _build_snippet(text: str, max_chars: int = 280) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    trimmed = cleaned[:max_chars]
    last_space = trimmed.rfind(" ")
    if last_space > max_chars // 2:
        trimmed = trimmed[:last_space]
    return trimmed.rstrip() + "..."


def extract_citations(chunks: list[dict[str, Any]], start_index: int = 1) -> list[Citation]:
    citations: list[Citation] = []
    for index, chunk in enumerate(chunks, start_index):
        meta = chunk.get("metadata", {})
        snippet = _build_snippet(str(chunk.get("text", "")))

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
                index=index,
                document_id=str(meta.get("document_id", "unknown")),
                title=str(meta.get("title", "Untitled")),
                source_type=str(meta.get("source_type", "unknown")),
                section=section,
                page=page,
                snippet=snippet,
            )
        )
    return citations
