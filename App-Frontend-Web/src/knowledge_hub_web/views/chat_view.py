from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import query_knowledge
from knowledge_hub_web.config import ROLE_ACCESS_LEVELS, SOURCE_TYPES
from knowledge_hub_web.thread_store import (
    append_thread_message,
    create_thread,
    get_thread_messages,
    update_thread_meta,
)


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Source Citations ({len(citations)})", expanded=False):
        for index, citation in enumerate(citations, start=1):
            doc_id = citation.get("document_id", "unknown")
            title = citation.get("title", "Untitled")
            source_type = citation.get("source_type", "unknown")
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


def render_chat_view(thread: dict[str, Any], role: str) -> None:
    thread_id = str(thread.get("thread_id", ""))
    widget_key = thread_id or "draft_chat"
    display_thread_id = thread_id or "New (unsaved)"
    st.subheader("Knowledge Base Q&A")

    allowed_levels = ROLE_ACCESS_LEVELS.get(role, [])
    st.caption(f"Thread: `{display_thread_id}` | Active Role Access Levels: `{', '.join(allowed_levels)}`")

    col_sources, col_topk = st.columns([3, 1])
    with col_sources:
        selected_sources = st.multiselect(
            "Filter by Source Type",
            options=SOURCE_TYPES,
            default=SOURCE_TYPES,
            key=f"sources_{widget_key}",
        )
    with col_topk:
        top_k = st.slider("Top K", min_value=1, max_value=20, value=5, key=f"topk_{widget_key}")

    messages: list[dict[str, Any]] = []
    if thread_id:
        messages = get_thread_messages(thread_id)
    for msg in messages:
        sender = str(msg["sender"])
        content = str(msg["content"])
        payload = msg.get("payload", {})
        with st.chat_message(sender):
            if sender == "assistant" and "insufficient evidence" in content.lower():
                st.warning("Abstained — insufficient grounded evidence for your role/filter.")
            st.markdown(content)
            if sender == "assistant":
                applied = payload.get("applied_filters")
                if applied:
                    st.caption(f"Applied Filters: `{applied}`")
                _render_citations(payload.get("citations", []))

    prompt = st.chat_input("Ask a policy, SOP, or historical claim question...")
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    short_title = prompt.strip()[:42]
    if len(prompt.strip()) > 42:
        short_title = short_title + "..."

    if not thread_id:
        created = create_thread(mode="chat", role=role, title=short_title)
        thread_id = str(created["thread_id"])
        st.session_state["active_thread_id"] = thread_id
    elif str(thread.get("title", "")) == "New Policy Chat":
        update_thread_meta(thread_id=thread_id, title=short_title)

    append_thread_message(thread_id=thread_id, sender="user", content=prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching KnowledgeHub..."):
            response = query_knowledge(
                question=prompt,
                role=role,
                session_id=thread_id,
                source_types=selected_sources,
                top_k=top_k,
            )

        if response.get("correlation_id"):
            st.session_state["last_correlation_id"] = response["correlation_id"]

        if not response.get("ok"):
            err_code = response.get("error_code", "ERROR")
            err_msg = response.get("message", "Query failed")
            st.error(f"{err_code}: {err_msg}")
            return

        answer_text = str(response.get("answer", ""))
        citations = response.get("citations", [])
        applied_filters = {
            "role": role,
            "access_levels": allowed_levels,
            "source_types": selected_sources,
            "top_k": top_k,
        }

        if "insufficient evidence" in answer_text.lower():
            st.warning("Abstained — insufficient grounded evidence for your role/filter.")
        st.markdown(answer_text)
        st.caption(f"Applied Filters: `{applied_filters}`")
        _render_citations(citations)

        append_thread_message(
            thread_id=thread_id,
            sender="assistant",
            content=answer_text,
            payload={
                "citations": citations,
                "applied_filters": applied_filters,
                "retrieved_count": response.get("retrieved_count", 0),
            },
        )
    st.rerun()
