import streamlit as st

from knowledge_hub_web.api_client import check_health, ingest_documents
from knowledge_hub_web.config import ROLE_LABELS
from knowledge_hub_web.thread_store import create_thread, delete_thread, get_thread, list_threads
from knowledge_hub_web.views.assessment_view import render_assessment_view
from knowledge_hub_web.views.chat_view import render_chat_view
from knowledge_hub_web.views.review_audit_view import render_review_audit_view


def _init_session_state() -> None:
    if "active_role" not in st.session_state:
        st.session_state["active_role"] = "claims_officer"
    if "active_view" not in st.session_state:
        st.session_state["active_view"] = "chat"
    if "active_thread_id" not in st.session_state:
        existing = list_threads(limit=1)
        if existing:
            st.session_state["active_thread_id"] = existing[0]["thread_id"]
            st.session_state["active_view"] = existing[0]["mode"]
        else:
            created = create_thread(mode="chat", role=st.session_state["active_role"])
            st.session_state["active_thread_id"] = created["thread_id"]
            st.session_state["active_view"] = "chat"
    if "last_correlation_id" not in st.session_state:
        st.session_state["last_correlation_id"] = ""


@st.cache_data(ttl=30, show_spinner=False)
def _cached_check_health() -> dict[str, object]:
    return check_health()


def _render_health_status(health_slot: st.delta_generator.DeltaGenerator) -> None:
    health = _cached_check_health()
    with health_slot.container():
        if health.get("ok") and health.get("status") == "ok":
            st.success("API: Online (SQLite + ChromaDB)")
        elif health.get("ok"):
            st.warning(f"API: {health.get('status', 'degraded')}")
        else:
            st.error("API: Offline")

        corr_id = st.session_state.get("last_correlation_id", "")
        if corr_id:
            st.caption(f"Trace ID: `{corr_id}`")


def _render_top_bar() -> tuple[str, st.delta_generator.DeltaGenerator]:
    col_brand, col_role, col_health = st.columns([3, 2, 2])
    with col_brand:
        st.title("KnowledgeHub")
        st.caption("Northstar Assurance — Motor Claims Decision Support (Synthetic Data Only)")

    with col_role:
        role_keys = list(ROLE_LABELS.keys())
        current_role = str(st.session_state.get("active_role", "claims_officer"))
        current_index = 0
        if current_role in role_keys:
            current_index = role_keys.index(current_role)

        def _format_role(role_key: str) -> str:
            return ROLE_LABELS.get(role_key, role_key)

        selected_role = st.radio(
            "Active Role",
            options=role_keys,
            index=current_index,
            format_func=_format_role,
            horizontal=True,
            key="role_switcher",
        )
        st.session_state["active_role"] = selected_role

    with col_health:
        health_slot = st.empty()
        health_slot.info("API: Checking...")

    return str(st.session_state["active_role"]), health_slot


def _render_sidebar(role: str) -> None:
    with st.sidebar:
        st.markdown("## Navigation")
        btn_chat, btn_assess = st.columns(2)
        if btn_chat.button("Chat", width="stretch", type="primary"):
            new_chat = create_thread(mode="chat", role=role)
            st.session_state["active_thread_id"] = new_chat["thread_id"]
            st.session_state["active_view"] = "chat"
            st.rerun()

        if btn_assess.button("Assessment", width="stretch", type="primary"):
            new_assess = create_thread(mode="assessment", role=role)
            st.session_state["active_thread_id"] = new_assess["thread_id"]
            st.session_state["active_view"] = "assessment"
            st.rerun()

        if st.button("Reviewer Queue & Audit", width="stretch"):
            st.session_state["active_view"] = "review_audit"
            st.rerun()

        st.divider()
        st.markdown("### Previous Threads")
        threads = list_threads(limit=30)
        active_thread_id = st.session_state.get("active_thread_id", "")

        if not threads:
            st.caption("No saved threads yet.")
        else:
            for item in threads:
                tid = str(item["thread_id"])
                mode = str(item["mode"])
                title = str(item["title"])
                icon = "💬"
                if mode == "assessment":
                    icon = "📋"

                label = f"{icon} {title}"
                if tid == active_thread_id and st.session_state.get("active_view") != "review_audit":
                    label = f"▶ {label}"

                col_open, col_del = st.columns([5, 1])
                if col_open.button(label, key=f"open_{tid}", width="stretch"):
                    st.session_state["active_thread_id"] = tid
                    st.session_state["active_view"] = mode
                    st.rerun()
                if col_del.button("✕", key=f"del_{tid}", width="stretch"):
                    delete_thread(tid)
                    if tid == active_thread_id:
                        remaining = list_threads(limit=1)
                        if remaining:
                            st.session_state["active_thread_id"] = remaining[0]["thread_id"]
                            st.session_state["active_view"] = remaining[0]["mode"]
                        else:
                            created = create_thread(mode="chat", role=role)
                            st.session_state["active_thread_id"] = created["thread_id"]
                            st.session_state["active_view"] = "chat"
                    st.rerun()

        st.divider()
        _render_ingest_expander(role=role)


@st.fragment
def _render_ingest_expander(role: str) -> None:
    with st.expander("Corpus Ingestion", expanded=False):
        doc_id = st.text_input("Optional Document ID", placeholder="e.g. POL-001", key="ingest_doc_id")
        if st.button("Run Ingest / Re-index", width="stretch"):
            with st.spinner("Indexing corpus..."):
                res = ingest_documents(role=role, document_id=doc_id)
            if res.get("ok"):
                st.success(f"Indexed {res.get('indexed_chunks', 0)} chunks.")
            else:
                st.error(f"{res.get('error_code', 'ERROR')}: {res.get('message', 'Ingest failed')}")


def main() -> None:
    st.set_page_config(page_title="KnowledgeHub — Northstar Assurance", layout="wide")
    _init_session_state()
    role, health_slot = _render_top_bar()
    _render_sidebar(role=role)

    st.divider()
    active_view = st.session_state.get("active_view", "chat")
    if active_view == "review_audit":
        render_review_audit_view(role=role)
    else:
        active_thread_id = str(st.session_state.get("active_thread_id", ""))
        thread = get_thread(active_thread_id)
        if thread is None:
            thread = create_thread(mode=active_view, role=role)
            st.session_state["active_thread_id"] = thread["thread_id"]

        if active_view == "assessment":
            render_assessment_view(thread=thread, role=role)
        else:
            render_chat_view(thread=thread, role=role)

    _render_health_status(health_slot)


if __name__ == "__main__":
    main()
