from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import query_knowledge
from knowledge_hub_web.cache import get_chat_executor
from knowledge_hub_web.config import ROLE_ACCESS_LEVELS, SOURCE_TYPES, TOP_K
from knowledge_hub_web.helpers import record_correlation_id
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


def _persist_chat_job_result(thread_id: str, job: dict[str, Any], response: dict[str, Any]) -> None:
    record_correlation_id(response)
    if not response.get("ok"):
        err_code = response.get("error_code", "ERROR")
        err_msg = response.get("message", "Query failed")
        append_thread_message(
            thread_id=thread_id,
            sender="assistant",
            content=f"{err_code}: {err_msg}",
            payload={"is_error": True},
        )
        return

    answer_text = str(response.get("answer", ""))
    citations = response.get("citations", [])
    applied_filters = {
        "role": job["role"],
        "access_levels": job["allowed_levels"],
        "source_types": job["selected_sources"],
        "top_k": job["top_k"],
    }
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


def _drain_completed_chat_jobs(active_thread_id: str) -> None:
    pending_jobs = st.session_state.get("pending_chat_jobs", {})
    completed_ids: list[str] = []
    for job_thread_id, job in pending_jobs.items():
        if job_thread_id != active_thread_id and job["future"].done():
            completed_ids.append(job_thread_id)
    for job_thread_id in completed_ids:
        finished_job = pending_jobs.pop(job_thread_id)
        _persist_chat_job_result(job_thread_id, finished_job, finished_job["future"].result())


@st.fragment(run_every="0.3s")
def _poll_pending_chat(thread_id: str) -> None:
    pending_jobs = st.session_state.get("pending_chat_jobs", {})
    job = pending_jobs.get(thread_id)
    if not job:
        return

    future = job["future"]
    if not future.done():
        with st.chat_message("assistant"):
            st.markdown(
                """
                <div style="display:flex;align-items:center;gap:10px;padding:14px 16px;
                            border-radius:8px;background-color:rgba(28,131,225,0.12);color:#90caf9;">
                    <div style="width:16px;height:16px;border:2px solid #90caf9;border-top-color:transparent;
                                border-radius:50%;animation:kh-spin 0.8s linear infinite;"></div>
                    <span>Searching KnowledgeHub...</span>
                </div>
                <style>@keyframes kh-spin{to{transform:rotate(360deg);}}</style>
                """,
                unsafe_allow_html=True,
            )
        return

    pending_jobs.pop(thread_id, None)
    _persist_chat_job_result(thread_id, job, future.result())
    st.rerun(scope="app")


def render_chat_view(thread: dict[str, Any], role: str) -> None:
    thread_id = str(thread.get("thread_id", ""))
    _drain_completed_chat_jobs(thread_id)

    allowed_levels = ROLE_ACCESS_LEVELS.get(role, [])
    selected_sources = SOURCE_TYPES
    top_k = TOP_K

    messages: list[dict[str, Any]] = []
    if thread_id:
        messages = get_thread_messages(thread_id)

    pending_jobs = st.session_state.get("pending_chat_jobs", {})
    has_activity = bool(messages) or (bool(thread_id) and thread_id in pending_jobs)
    placeholder_text = "Ask a policy, SOP, or historical claim question..."

    if not has_activity:
        st.markdown("<div style='height: 22vh;'></div>", unsafe_allow_html=True)
        _, center_col, _ = st.columns([1, 2.5, 1])
        with center_col:
            st.markdown(
                "<h2 style='text-align: center; margin-bottom: 1rem;'>Chat about policies and claims</h2>",
                unsafe_allow_html=True,
            )
            prompt = st.chat_input(placeholder_text)
    else:
        st.subheader("Chat about policies and claims")
        for msg in messages:
            sender = str(msg["sender"])
            content = str(msg["content"])
            payload = msg.get("payload", {})
            with st.chat_message(sender):
                if payload.get("is_error"):
                    st.error(content)
                else:
                    if sender == "assistant" and "insufficient evidence" in content.lower():
                        st.warning("Abstained — insufficient grounded evidence for your role/filter.")
                    st.markdown(content)
                    if sender == "assistant":
                        _render_citations(payload.get("citations", []))

        if thread_id and thread_id in pending_jobs:
            _poll_pending_chat(thread_id)

        prompt = st.chat_input(placeholder_text)

    if not prompt:
        return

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

    future = get_chat_executor().submit(
        query_knowledge,
        question=prompt,
        role=role,
        session_id=thread_id,
        source_types=selected_sources,
        top_k=top_k,
    )
    if "pending_chat_jobs" not in st.session_state:
        st.session_state["pending_chat_jobs"] = {}
    st.session_state["pending_chat_jobs"][thread_id] = {
        "future": future,
        "role": role,
        "allowed_levels": allowed_levels,
        "selected_sources": selected_sources,
        "top_k": top_k,
    }
    st.rerun()
