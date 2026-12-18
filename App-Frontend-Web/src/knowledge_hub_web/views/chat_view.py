from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import query_knowledge
from knowledge_hub_web.cache import get_chat_executor
from knowledge_hub_web.components.citations import (
    format_inline_citations,
    inject_citation_styles,
    render_citations,
)
from knowledge_hub_web.config import ROLE_ACCESS_LEVELS, SOURCE_TYPES, TOP_K
from knowledge_hub_web.helpers import record_correlation_id
from knowledge_hub_web.thread_store import (
    append_thread_message,
    create_thread,
    get_thread_messages,
    update_thread_meta,
)


def _resolve_future_result(future: Any) -> dict[str, Any]:
    try:
        return dict(future.result())
    except Exception:
        return {
            "ok": False,
            "error_code": "QUERY_ERROR",
            "message": "Something went wrong while processing your question.",
        }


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
    for job_thread_id, job in list(pending_jobs.items()):
        if job_thread_id != active_thread_id and job["future"].done():
            finished_job = pending_jobs.pop(job_thread_id)
            _persist_chat_job_result(job_thread_id, finished_job, _resolve_future_result(finished_job["future"]))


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
    _persist_chat_job_result(thread_id, job, _resolve_future_result(future))
    st.rerun(scope="app")


def _render_empty_chat(placeholder_text: str) -> str | None:
    st.markdown("<div style='height: 22vh;'></div>", unsafe_allow_html=True)
    _, center_col, _ = st.columns([1, 2.5, 1])
    with center_col:
        st.markdown(
            "<h2 style='text-align: center; margin-bottom: 1rem;'>Chat about policies and claims</h2>",
            unsafe_allow_html=True,
        )
        return st.chat_input(placeholder_text)


def _render_chat_history(messages: list[dict[str, Any]]) -> None:
    st.subheader("Chat about policies and claims")
    inject_citation_styles()
    for msg_index, msg in enumerate(messages):
        sender = str(msg["sender"])
        content = str(msg["content"])
        payload = msg.get("payload", {})
        message_key = str(msg.get("message_id") or msg_index)
        with st.chat_message(sender):
            if payload.get("is_error"):
                st.error(content)
            elif sender == "assistant":
                if "insufficient evidence" in content.lower():
                    st.warning("Abstained — insufficient grounded evidence for your role/filter.")
                citations = payload.get("citations", [])
                formatted_content, has_inline = format_inline_citations(content, citations, message_key=message_key)
                st.markdown(formatted_content, unsafe_allow_html=has_inline)
                render_citations(citations, message_key=message_key)
            else:
                st.markdown(content)


def _handle_chat_prompt(prompt: str, thread: dict[str, Any], role: str) -> None:
    thread_id = str(thread.get("thread_id", ""))
    allowed_levels = ROLE_ACCESS_LEVELS.get(role, [])
    selected_sources = SOURCE_TYPES
    top_k = TOP_K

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


def render_chat_view(thread: dict[str, Any], role: str) -> None:
    thread_id = str(thread.get("thread_id", ""))
    _drain_completed_chat_jobs(thread_id)

    messages: list[dict[str, Any]] = []
    if thread_id:
        messages = get_thread_messages(thread_id)

    pending_jobs = st.session_state.get("pending_chat_jobs", {})
    has_activity = bool(messages) or (bool(thread_id) and thread_id in pending_jobs)
    placeholder_text = "Ask a policy, SOP, or historical claim question..."

    if not has_activity:
        prompt = _render_empty_chat(placeholder_text)
    else:
        _render_chat_history(messages)
        if thread_id and thread_id in pending_jobs:
            _poll_pending_chat(thread_id)
        prompt = st.chat_input(placeholder_text, disabled=thread_id in pending_jobs)

    if prompt:
        _handle_chat_prompt(prompt, thread, role)
