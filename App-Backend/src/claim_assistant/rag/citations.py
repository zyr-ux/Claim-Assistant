import re
from typing import Any

from claim_assistant.schemas.assessment import Citation

_CITATION_INDEX_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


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


def filter_citations_by_answer(answer_text: str, citations: list[Any]) -> tuple[str, list[Any]]:
    if not answer_text or not citations:
        return answer_text, []

    citations_by_index: dict[int, Any] = {}
    for citation in citations:
        if isinstance(citation, dict):
            index_val = citation.get("index")
        else:
            index_val = getattr(citation, "index", None)
        if index_val is not None:
            citations_by_index[int(index_val)] = citation

    renumber_map: dict[int, int] = {}
    next_index = 1
    for match in _CITATION_INDEX_PATTERN.finditer(answer_text):
        for raw_index in match.group(1).split(","):
            old_index = int(raw_index.strip())
            if old_index in citations_by_index and old_index not in renumber_map:
                renumber_map[old_index] = next_index
                next_index += 1

    if not renumber_map:
        return answer_text, []

    renumbered_citations: list[Any] = []
    for old_index, new_index in renumber_map.items():
        citation = citations_by_index[old_index]
        if isinstance(citation, dict):
            updated = dict(citation)
            updated["index"] = new_index
            renumbered_citations.append(updated)
        else:
            renumbered_citations.append(citation.model_copy(update={"index": new_index}))

    def _replace_marker(match: re.Match[str]) -> str:
        rendered_parts: list[str] = []
        matched_any = False
        for raw_index in match.group(1).split(","):
            old_index = int(raw_index.strip())
            new_index = renumber_map.get(old_index)
            if new_index is None:
                rendered_parts.append(f"[{old_index}]")
            else:
                matched_any = True
                rendered_parts.append(f"[{new_index}]")
        if not matched_any:
            return match.group(0)
        return "".join(rendered_parts)

    updated_text = _CITATION_INDEX_PATTERN.sub(_replace_marker, answer_text)
    return updated_text, renumbered_citations
