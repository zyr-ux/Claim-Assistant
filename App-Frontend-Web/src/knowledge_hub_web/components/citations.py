import html
import re
from typing import Any

import streamlit as st

_CITATION_NUMBER_PATTERN = re.compile(r"\[(\d+)\]")

_CITATION_TOOLTIP_ASSETS = """
<style>
.kh-cite{position:relative;display:inline-block}
.kh-cite-sup{color:#6ea8fe;font-size:.75em;font-weight:600;cursor:pointer;padding:0 2px;
    vertical-align:super;line-height:0}
.kh-cite-link{color:inherit;text-decoration:none}
.kh-cite:hover .kh-cite-link,.kh-cite:focus-within .kh-cite-link{text-decoration:underline}
.kh-cite-card{display:none;position:absolute;bottom:calc(100% + 8px);left:50%;transform:translateX(-50%);
    width:min(340px,75vw);z-index:9999;background:#1e2128;color:#e8eaed;
    border:1px solid rgba(255,255,255,.16);border-radius:8px;padding:10px 12px;
    box-shadow:0 8px 24px rgba(0,0,0,.45);font-size:.85rem;line-height:1.45;font-weight:400;
    text-align:left;white-space:normal}
.kh-cite-card::before{content:"";position:absolute;top:100%;left:0;right:0;height:10px}
.kh-cite-card::after{content:"";position:absolute;top:100%;left:50%;transform:translateX(-50%);
    border:6px solid transparent;border-top-color:#1e2128}
.kh-cite:hover .kh-cite-card,.kh-cite:focus-within .kh-cite-card{display:block}
.kh-cite-title{display:block;font-weight:600;color:#fff;margin-bottom:2px}
.kh-cite-meta{display:block;font-size:.78rem;color:#9aa0a6}
.kh-cite-snippet{display:-webkit-box;-webkit-line-clamp:5;-webkit-box-orient:vertical;overflow:hidden;
    margin-top:6px;color:#d2d6dc}
.kh-cite-ref{display:inline-block;padding:2px 4px;border-radius:4px;transition:background-color .3s ease}
.kh-cite-ref-highlight{background-color:rgba(110,168,254,.2)}
</style>
<script>
if (!window.__khCiteClickBound) {
    window.__khCiteClickBound = true;
    document.addEventListener("click", function (event) {
        const link = event.target.closest("a.kh-cite-link[data-cite-target]");
        if (!link) return;
        event.preventDefault();
        const target = document.getElementById(link.dataset.citeTarget);
        if (!target) return;
        const details = target.closest("details");
        if (details && !details.open) {
            const summary = details.querySelector("summary");
            if (summary) {
                summary.click();
            } else {
                details.open = true;
            }
        }
        requestAnimationFrame(function () {
            target.scrollIntoView({ behavior: "smooth", block: "center" });
            target.classList.add("kh-cite-ref-highlight");
            setTimeout(function () {
                target.classList.remove("kh-cite-ref-highlight");
            }, 1500);
        });
    });
}
</script>
"""


def inject_citation_styles() -> None:
    st.html(_CITATION_TOOLTIP_ASSETS, unsafe_allow_javascript=True)


def citation_anchor_id(message_key: str, index: int) -> str:
    safe_key = re.sub(r"[^A-Za-z0-9_-]", "-", message_key)
    return f"kh-cite-{safe_key}-{index}"


def citation_html(index: int, citation: dict[str, Any], message_key: str = "msg") -> str:
    doc_id = html.escape(str(citation["document_id"]), quote=True)
    title = html.escape(str(citation["title"]), quote=True)
    source_type = html.escape(str(citation["source_type"]), quote=True)
    anchor_id = citation_anchor_id(message_key, index)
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
        f'<span class="kh-cite"><sup class="kh-cite-sup">'
        f'<a class="kh-cite-link" href="#{anchor_id}" data-cite-target="{anchor_id}">[{index}]</a>'
        f'</sup><span class="kh-cite-card"><span class="kh-cite-title">{title}</span>'
        f'<span class="kh-cite-meta">{" · ".join(meta_parts)}</span>{snippet_html}</span></span>'
    )


def format_inline_citations(
    content: str,
    citations: list[dict[str, Any]],
    message_key: str = "msg",
) -> tuple[str, bool]:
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
        return citation_html(index, citation, message_key=message_key)

    return (_CITATION_NUMBER_PATTERN.sub(_replace_marker, content), has_inline)


def render_citations(citations: list[dict[str, Any]], message_key: str = "msg") -> None:
    if not citations:
        return
    with st.expander(f"Source Citations ({len(citations)})", expanded=False):
        for citation in citations:
            index = int(citation["index"])
            anchor_id = citation_anchor_id(message_key, index)
            doc_id = html.escape(str(citation["document_id"]), quote=True)
            title = html.escape(str(citation["title"]), quote=True)
            source_type = html.escape(str(citation["source_type"]), quote=True)
            section = citation.get("section")
            page = citation.get("page")
            snippet = citation.get("snippet", "")

            location_parts: list[str] = []
            if section:
                location_parts.append(f"Section: {section}")
            if page is not None:
                location_parts.append(f"Page: {page}")
            location_text = " | ".join(location_parts)

            st.markdown(
                f'<span id="{anchor_id}" class="kh-cite-ref">'
                f'<sup class="kh-cite-sup">[{index}]</sup> '
                f'<strong><code>{doc_id}</code> — {title}</strong> (<code>{source_type}</code>)'
                f"</span>",
                unsafe_allow_html=True,
            )
            if location_text:
                st.caption(location_text)
            if snippet:
                st.text(snippet)
