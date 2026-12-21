import threading
import time
from typing import Any

import streamlit as st

from claim_assistant_web.api_client import (
    append_thread_message,
    create_thread,
    get_thread_messages,
    stream_knowledge_query,
    update_thread_meta,
)
from claim_assistant_web.cache import get_chat_executor
from claim_assistant_web.components.citations import (
    format_inline_citations,
    inject_citation_styles,
    render_citations,
)
from claim_assistant_web.config import ROLE_ACCESS_LEVELS, SOURCE_TYPES, TOP_K
from claim_assistant_web.helpers import record_correlation_id, render_api_error


def _resolve_future_result(future: Any) -> dict[str, Any]:
    try:
        return dict(future.result())
    except Exception:
        return {
            "ok": False,
            "error_code": "QUERY_ERROR",
            "message": "Something went wrong while processing your question.",
        }


def _run_streaming_chat_job(
    question: str,
    role: str,
    session_id: str,
    source_types: list[str],
    top_k: int,
    steps: list[dict[str, str]],
    steps_lock: threading.Lock,
    started_at: float,
) -> dict[str, Any]:
    final_response: dict[str, Any] | None = None
    for event in stream_knowledge_query(
        question=question,
        role=role,
        session_id=session_id,
        source_types=source_types,
        top_k=top_k,
    ):
        event_name = str(event.get("event", ""))
        if event_name in ("step", "tool_call", "tool_result"):
            step_entry = {
                "label": str(event.get("label", event_name)),
                "detail": str(event.get("detail", "")),
            }
            with steps_lock:
                steps.append(step_entry)
        elif event_name == "failed":
            elapsed = max(1, round(time.monotonic() - started_at))
            with steps_lock:
                recorded_steps = list(steps)
            return {
                "ok": False,
                "error_code": event.get("error_code", "ERROR"),
                "message": event.get("error", "Query failed"),
                "correlation_id": event.get("correlation_id", ""),
                "steps": recorded_steps,
                "seconds": elapsed,
            }
        elif event_name == "completed":
            elapsed = max(1, round(time.monotonic() - started_at))
            with steps_lock:
                recorded_steps = list(steps)
            final_response = {
                "ok": True,
                "answer": event.get("answer", ""),
                "citations": event.get("citations", []),
                "retrieved_count": event.get("retrieved_count", 0),
                "correlation_id": event.get("correlation_id", ""),
                "steps": recorded_steps,
                "seconds": elapsed,
            }

    if final_response is not None:
        return final_response

    elapsed = max(1, round(time.monotonic() - started_at))
    with steps_lock:
        recorded_steps = list(steps)
    return {
        "ok": False,
        "error_code": "STREAM_ERROR",
        "message": "Response stream ended before completion.",
        "steps": recorded_steps,
        "seconds": elapsed,
    }


def _render_thinking_steps(
    steps: list[dict[str, str]],
    is_running: bool,
    seconds: int = 0,
) -> None:
    if is_running:
        thinking = st.status(":shimmer[Thinking]", type="compact", expanded=True)
        for idx, step in enumerate(steps):
            step_state = "complete"
            if idx == len(steps) - 1:
                step_state = "running"
            step_box = thinking.status(step["label"], type="step", state=step_state)
            if step.get("detail"):
                step_box.markdown(step["detail"])
        return

    if not steps:
        return

    unit = "seconds"
    if seconds == 1:
        unit = "second"
    thinking = st.status(f"Thought for {seconds} {unit}", type="compact", state="complete", expanded=False)
    for step in steps:
        step_box = thinking.status(step["label"], type="step", state="complete")
        if step.get("detail"):
            step_box.markdown(step["detail"])


def _persist_chat_job_result(thread_id: str, job: dict[str, Any], response: dict[str, Any]) -> None:
    record_correlation_id(response)
    if not response.get("ok"):
        err_code = response.get("error_code", "ERROR")
        err_msg = response.get("message", "Query failed")
        append_thread_message(
            thread_id=thread_id,
            sender="assistant",
            content=f"{err_code}: {err_msg}",
            role=job["role"],
            payload={
                "is_error": True,
                "steps": response.get("steps", []),
                "seconds": response.get("seconds", 0),
            },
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
        role=job["role"],
        payload={
            "citations": citations,
            "applied_filters": applied_filters,
            "retrieved_count": response.get("retrieved_count", 0),
            "steps": response.get("steps", []),
            "seconds": response.get("seconds", 0),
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
        with job["steps_lock"]:
            current_steps = list(job["steps"])
        with st.chat_message("assistant"):
            _render_thinking_steps(current_steps, is_running=True)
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


def _inject_chat_alignment_styles() -> None:
    st.html(
        """
        <style>
        .stChatMessage:has([data-testid="stChatMessageAvatarUser"]) {
            width: fit-content;
            max-width: 75%;
            margin-left: auto;
            padding: 0.75rem 1.25rem;
            box-sizing: border-box;
        }

        [data-testid="stChatMessageAvatarUser"],
        [data-testid="stChatMessageAvatarAssistant"] {
            display: none;
        }

        [data-testid="stChatMessageAvatarUser"] + [data-testid="stChatMessageContent"] * {
            text-align: right;
        }
        </style>
        """
    )


def _render_header_title(title: str) -> None:
    css_title = title.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")
    st.html(
        f"""
        <style>
        header[data-testid="stHeader"] [data-testid="stToolbar"] > div {{
            display: flex;
            align-items: center;
            gap: 1rem;
            width: 100%;
        }}

        header[data-testid="stHeader"] [data-testid="stToolbar"] > div > :first-child {{
            order: 0;
            flex: 0 0 auto;
        }}

        header[data-testid="stHeader"] [data-testid="stToolbar"] > div::before {{
            content: "{css_title}";
            order: 1;
            flex: 1 1 auto;
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--text-color, inherit);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            min-width: 0;
        }}

        header[data-testid="stHeader"] [data-testid="stToolbar"] > div > :last-child {{
            order: 2;
            flex: 0 0 auto;
        }}
        </style>
        """
    )


def _render_chat_history(messages: list[dict[str, Any]], title: str) -> None:
    _render_header_title(title)
    inject_citation_styles()
    _inject_chat_alignment_styles()
    for msg_index, msg in enumerate(messages):
        sender = str(msg["sender"])
        content = str(msg["content"])
        payload = msg.get("payload", {})
        message_key = str(msg.get("message_id") or msg_index)
        with st.chat_message(sender):
            if payload.get("is_error"):
                _render_thinking_steps(
                    payload.get("steps", []),
                    is_running=False,
                    seconds=int(payload.get("seconds", 0)),
                )
                st.error(content)
            elif sender == "assistant":
                _render_thinking_steps(
                    payload.get("steps", []),
                    is_running=False,
                    seconds=int(payload.get("seconds", 0)),
                )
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
        if not created.get("ok"):
            render_api_error(created, "Failed to create thread")
            return
        thread_id = str(created["thread_id"])
        st.session_state["active_thread_id"] = thread_id
    elif str(thread.get("title", "")) == "New Policy Chat":
        update_thread_meta(thread_id=thread_id, role=role, title=short_title)

    append_res = append_thread_message(thread_id=thread_id, sender="user", content=prompt, role=role)
    if not append_res.get("ok"):
        render_api_error(append_res, "Failed to save message")
        return

    steps: list[dict[str, str]] = []
    steps_lock = threading.Lock()
    started_at = time.monotonic()
    future = get_chat_executor().submit(
        _run_streaming_chat_job,
        question=prompt,
        role=role,
        session_id=thread_id,
        source_types=selected_sources,
        top_k=top_k,
        steps=steps,
        steps_lock=steps_lock,
        started_at=started_at,
    )
    if "pending_chat_jobs" not in st.session_state:
        st.session_state["pending_chat_jobs"] = {}
    st.session_state["pending_chat_jobs"][thread_id] = {
        "future": future,
        "steps": steps,
        "steps_lock": steps_lock,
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
        messages_res = get_thread_messages(thread_id, role=role)
        if messages_res.get("ok"):
            messages = messages_res.get("messages", [])
        else:
            render_api_error(messages_res, "Failed to load messages")

    pending_jobs = st.session_state.get("pending_chat_jobs", {})
    has_activity = bool(messages) or (bool(thread_id) and thread_id in pending_jobs)
    placeholder_text = "Ask a policy, SOP, or historical claim question..."

    if not has_activity:
        prompt = _render_empty_chat(placeholder_text)
    else:
        title = str(thread.get("title", "")).strip()
        if not title:
            title = "Chat about policies and claims"
        _render_chat_history(messages, title=title)
        if thread_id and thread_id in pending_jobs:
            _poll_pending_chat(thread_id)
        prompt = st.chat_input(placeholder_text, disabled=thread_id in pending_jobs)

    if prompt:
        _handle_chat_prompt(prompt, thread, role)
