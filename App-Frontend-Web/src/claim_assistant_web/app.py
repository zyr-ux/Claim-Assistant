from pathlib import Path

import streamlit as st

from claim_assistant_web.api_client import get_thread
from claim_assistant_web.components.sidebar import render_sidebar
from claim_assistant_web.views.assessment_view import render_assessment_view
from claim_assistant_web.views.chat_view import render_chat_view
from claim_assistant_web.views.evaluation_view import render_evaluation_view
from claim_assistant_web.views.review_audit_view import render_review_audit_view

LOGO_PATH = Path(__file__).resolve().parents[2] / "assets" / "logo.svg"


def _init_session_state() -> None:
    if "active_role" not in st.session_state:
        st.session_state["active_role"] = "claims_officer"
    if "active_view" not in st.session_state:
        st.session_state["active_view"] = "chat"
    if "active_thread_id" not in st.session_state:
        st.session_state["active_thread_id"] = ""
    if "last_correlation_id" not in st.session_state:
        st.session_state["last_correlation_id"] = ""


def main() -> None:
    st.set_page_config(page_title="Claim Assistant — Northstar Assurance", layout="wide")
    st.logo(str(LOGO_PATH), size="large")
    _init_session_state()
    role = render_sidebar()

    active_view = st.session_state.get("active_view", "chat")
    if active_view == "review_audit":
        render_review_audit_view(role=role)
        return
    if active_view == "evaluation":
        render_evaluation_view(role=role)
        return

    active_thread_id = str(st.session_state.get("active_thread_id", ""))
    thread = None
    if active_thread_id:
        thread_res = get_thread(active_thread_id, role=role)
        if thread_res.get("ok"):
            thread = thread_res
    if thread is None:
        st.session_state["active_thread_id"] = ""
        default_title = "New Policy Chat"
        if active_view == "assessment":
            default_title = "New Claim Assessment"
        thread = {
            "thread_id": "",
            "mode": active_view,
            "title": default_title,
            "role": role,
            "claim_id": None,
        }

    if active_view == "assessment":
        render_assessment_view(thread=thread, role=role)
    else:
        render_chat_view(thread=thread, role=role)


if __name__ == "__main__":
    main()
