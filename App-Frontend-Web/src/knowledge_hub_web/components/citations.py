import html
import re
from typing import Any

import streamlit as st

_CITATION_NUMBER_PATTERN = re.compile(r"\[(\d+)\]")

_CITATION_TOOLTIP_CSS = """
<style>
.kh-cite{position:relative;display:inline-block}
.kh-cite-sup{color:#6ea8fe;font-size:.75em;font-weight:600;cursor:pointer;padding:0 2px;
    vertical-align:super;line-height:0}
.kh-cite:hover .kh-cite-sup,.kh-cite:focus-within .kh-cite-sup{text-decoration:underline}
.kh-cite-card{position:absolute;bottom:calc(100% + 8px);left:50%;transform:translateX(-50%);
    width:min(340px,75vw);z-index:9999;background:#1e2128;color:#e8eaed;
    border:1px solid rgba(255,255,255,.16);border-radius:8px;padding:10px 12px;
    box-shadow:0 8px 24px rgba(0,0,0,.45);font-size:.85rem;line-height:1.45;font-weight:400;
    text-align:left;white-space:normal;opacity:0;visibility:hidden;pointer-events:none;
    transition:opacity .15s ease,visibility .15s ease}
.kh-cite-card::before{content:"";position:absolute;top:100%;left:0;right:0;height:10px}
.kh-cite-card::after{content:"";position:absolute;top:100%;left:50%;transform:translateX(-50%);
    border:6px solid transparent;border-top-color:#1e2128}
.kh-cite:hover .kh-cite-card,.kh-cite:focus-within .kh-cite-card{opacity:1;visibility:visible;pointer-events:auto}
.kh-cite-title{display:block;font-weight:600;color:#fff;margin-bottom:2px}
.kh-cite-meta{display:block;font-size:.78rem;color:#9aa0a6}
.kh-cite-snippet{display:-webkit-box;-webkit-line-clamp:5;-webkit-box-orient:vertical;overflow:hidden;
    margin-top:6px;color:#d2d6dc}
</style>
"""


def inject_citation_styles() -> None:
    st.html(_CITATION_TOOLTIP_CSS)


def citation_html(index: int, citation: dict[str, Any]) -> str:
    doc_id = html.escape(str(citation["document_id"]), quote=True)
    title = html.escape(str(citation["title"]), quote=True)
    source_type = html.escape(str(citation["source_type"]), quote=True)
    meta_parts = [doc_id, source_type]
    if citation.get("section"):
        meta_parts.append(html.escape(str(citation["section"]), quote=True))
    if citation.get("page") is not None:
        meta_parts.append(f"Page {html.escape(str(citation['page']), quote=True)}")
    snippet = html.escape(str(citation.get("snippet", "")).strip(), quote=True)
    snippet_html = ""
    if snippet:
        snippet_html = f'<span class="kh-cite-snippet">{snippet}</span>'
    return (
        f'<span class="kh-cite" tabindex="0"><sup class="kh-cite-sup">[{index}]</sup>'
        f'<span class="kh-cite-card"><span class="kh-cite-title">{title}</span>'
        f'<span class="kh-cite-meta">{" · ".join(meta_parts)}</span>{snippet_html}</span></span>'
    )


def format_inline_citations(content: str, citations: list[dict[str, Any]]) -> tuple[str, bool]:
    if not content or not citations:
        return (content, False)

    citation_by_index: dict[int, dict[str, Any]] = {}
    for citation in citations:
        citation_by_index[int(citation["index"])] = citation

    has_inline = False

    def _replace_marker(match: re.Match[str]) -> str:
        nonlocal has_inline
        index = int(match.group(1))
        citation = citation_by_index.get(index)
        if citation is None:
            return match.group(0)
        has_inline = True
        return citation_html(index, citation)

    return (_CITATION_NUMBER_PATTERN.sub(_replace_marker, content), has_inline)


def render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Source Citations ({len(citations)})", expanded=False):
        for citation in citations:
            index = int(citation["index"])
            doc_id = citation["document_id"]
            title = citation["title"]
            source_type = citation["source_type"]
            section = citation.get("section")
            page = citation.get("page")
            snippet = citation.get("snippet", "")

            location_parts: list[str] = []
            if section:
                location_parts.append(f"Section: {section}")
            if page is not None:
                location_parts.append(f"Page: {page}")
            location_text = " | ".join(location_parts)

            st.markdown(f"**{index}. `{doc_id}` — {title}** (`{source_type}`)")
            if location_text:
                st.caption(location_text)
            if snippet:
                st.text(snippet)
