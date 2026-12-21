from typing import Literal

import streamlit as st

from claim_assistant_web.api_client import delete_thread, ingest_documents, list_threads
from claim_assistant_web.cache import cached_check_health
from claim_assistant_web.config import ROLE_LABELS
from claim_assistant_web.helpers import render_api_error


def render_thread_list_styles() -> None:
    st.html(
        """
        <style>
        [class*="st-key-thread_row_"] {
            border-radius: 0.5rem;
            padding: 0 0.25rem;
            margin-bottom: 0.25rem;
            transition: background-color 0.15s ease;
        }
        [class*="st-key-thread_row_"]:hover {
            background-color: rgba(255, 255, 255, 0.06);
        }
        [class*="st-key-thread_row_active_"] {
            background-color: rgba(255, 255, 255, 0.08);
        }
        [class*="st-key-open_"] button,
        [class*="st-key-open_"] button:hover,
        [class*="st-key-open_"] button:focus,
        [class*="st-key-open_"] button:active {
            background: transparent;
            border: none;
            color: inherit;
            justify-content: flex-start;
            text-align: left;
            padding-left: 0.625rem;
            overflow: hidden;
        }
        [class*="st-key-open_"] button > div {
            justify-content: flex-start;
            text-align: left;
            min-width: 0;
            max-width: 100%;
            overflow: hidden;
        }
        [class*="st-key-open_"] button p {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 0.95rem;
        }
        [class*="st-key-del_"] {
            opacity: 0;
            transition: opacity 0.15s ease;
        }
        [class*="st-key-thread_row_"]:hover [class*="st-key-del_"],
        [class*="st-key-thread_row_"]:focus-within [class*="st-key-del_"] {
            opacity: 1;
        }
        [class*="st-key-del_"] button,
        [class*="st-key-del_"] button:hover,
        [class*="st-key-del_"] button:focus,
        [class*="st-key-del_"] button:active {
            background: transparent;
            border: none;
            color: inherit;
        }
        </style>
        """
    )


def render_health_status() -> None:
    health = cached_check_health()
    if health.get("ok") and health.get("status") == "ok":
        st.success("Server: Online")
    elif health.get("ok"):
        st.warning(f"Server: {health.get('status', 'degraded')}")
    else:
        st.error("Server: Offline")


def select_thread(thread_id: str, mode: str) -> None:
    st.session_state["active_thread_id"] = thread_id
    st.session_state["active_view"] = mode


def open_new_view(view: str) -> None:
    st.session_state["active_thread_id"] = ""
    st.session_state["active_view"] = view


def set_active_view(view: str) -> None:
    st.session_state["active_view"] = view


def delete_thread_action(thread_id: str, role: str) -> None:
    active_thread_id = st.session_state.get("active_thread_id", "")
    delete_thread(thread_id, role=role)
    if thread_id == active_thread_id:
        list_res = list_threads(role=role, limit=1)
        remaining = list_res.get("threads", [])
        if list_res.get("ok") and remaining:
            st.session_state["active_thread_id"] = remaining[0]["thread_id"]
            st.session_state["active_view"] = remaining[0]["mode"]
        else:
            st.session_state["active_thread_id"] = ""
            st.session_state["active_view"] = "chat"


def render_thread_rows(
    items: list[dict[str, object]],
    active_thread_id: str,
    active_view: str,
    role: str,
) -> None:
    for item in items:
        tid = str(item["thread_id"])
        mode = str(item["mode"])
        title = str(item["title"])

        is_active = tid == active_thread_id and active_view != "review_audit"
        row_key = f"thread_row_{tid}"
        if is_active:
            row_key = f"thread_row_active_{tid}"

        with st.container(key=row_key):
            col_open, col_del = st.columns([5, 1], vertical_alignment="center")
            col_open.button(
                title,
                key=f"open_{tid}",
                width="stretch",
                type="tertiary",
                on_click=select_thread,
                args=(tid, mode),
            )
            col_del.button(
                "",
                icon=":material/close:",
                key=f"del_{tid}",
                width="stretch",
                type="tertiary",
                on_click=delete_thread_action,
                args=(tid, role),
            )


def render_threads_list(role: str) -> None:
    active_view = str(st.session_state.get("active_view", "chat"))
    active_thread_id = str(st.session_state.get("active_thread_id", ""))
    list_res = list_threads(role=role, limit=30)

    with st.container(gap=None):
        if not list_res.get("ok"):
            st.caption("Unable to load threads.")
            return

        threads = list_res.get("threads", [])
        if not threads:
            st.caption("No saved threads yet.")
            return

        assessment_threads: list[dict[str, object]] = []
        chat_threads: list[dict[str, object]] = []
        for item in threads:
            if str(item.get("mode", "")) == "assessment":
                assessment_threads.append(item)
            else:
                chat_threads.append(item)

        render_thread_list_styles()
        st.html(
            '<div style="font-size: 0.95rem; font-weight: 600; padding: 0.5rem 0.875rem 0.3rem 0.875rem;">Recents</div>'
        )
        if chat_threads:
            render_thread_rows(chat_threads, active_thread_id, active_view, role)
        if chat_threads and assessment_threads:
            st.html(
                '<div style="height: 3px; margin: 0.65rem 0.25rem; '
                'background-image: radial-gradient(circle, rgba(160, 160, 160, 0.55) 1.5px, transparent 1.5px); '
                'background-size: 10px 3px; background-repeat: repeat-x;"></div>'
            )
        if assessment_threads:
            render_thread_rows(assessment_threads, active_thread_id, active_view, role)


@st.fragment
def render_ingest_expander(role: str) -> None:
    with st.expander("Corpus Ingestion", expanded=False):
        doc_id = st.text_input("Optional Document ID", placeholder="e.g. POL-001", key="ingest_doc_id")
        if st.button("Run Ingest / Re-index", width="stretch"):
            with st.spinner("Indexing corpus..."):
                res = ingest_documents(role=role, document_id=doc_id)
            if res.get("ok"):
                st.success(f"Indexed {res.get('indexed_chunks', 0)} chunks.")
            else:
                render_api_error(res, "Ingest failed")


def nav_button_type(active_view: str, target_view: str) -> Literal["primary", "secondary"]:
    if active_view == target_view:
        return "primary"
    return "secondary"


def render_sidebar() -> str:
    active_view = str(st.session_state.get("active_view", "chat"))
    role = str(st.session_state.get("active_role", "claims_officer"))
    with st.sidebar:
        btn_chat, btn_assess = st.columns(2)
        btn_chat.button(
            "Chat",
            icon=":material/chat:",
            width="stretch",
            type=nav_button_type(active_view, "chat"),
            key="nav_chat",
            on_click=open_new_view,
            args=("chat",),
        )
        btn_assess.button(
            "Assessment",
            icon=":material/assignment:",
            width="stretch",
            type=nav_button_type(active_view, "assessment"),
            key="nav_assessment",
            on_click=open_new_view,
            args=("assessment",),
        )
        st.button(
            "Review and Audit",
            icon=":material/fact_check:",
            width="stretch",
            type=nav_button_type(active_view, "review_audit"),
            key="nav_review_audit",
            on_click=set_active_view,
            args=("review_audit",),
        )

        render_threads_list(role=role)

        st.html('<hr style="border: none; border-top: 1px solid rgba(128, 128, 128, 0.25); margin: 0.35rem 0;" />')
        render_ingest_expander(role=role)

        role_keys = list(ROLE_LABELS.keys())
        if role not in role_keys:
            role = role_keys[0]

        def _format_role(role_key: str) -> str:
            return ROLE_LABELS.get(role_key, role_key)

        def _sync_role_switcher() -> None:
            chosen = st.session_state.get("role_switcher")
            if chosen in ROLE_LABELS:
                st.session_state["active_role"] = chosen
            else:
                st.session_state["role_switcher"] = st.session_state.get("active_role", role_keys[0])

        selected_role = st.segmented_control(
            "Active role",
            options=role_keys,
            default=role,
            format_func=_format_role,
            selection_mode="single",
            label_visibility="collapsed",
            width="stretch",
            key="role_switcher",
            on_change=_sync_role_switcher,
        )
        if selected_role in ROLE_LABELS:
            role = str(selected_role)

        render_health_status()

    return role
