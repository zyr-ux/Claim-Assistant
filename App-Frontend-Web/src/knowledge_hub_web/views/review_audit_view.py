from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import submit_review_decision
from knowledge_hub_web.cache import (
    cached_get_case_audit,
    cached_list_reviews,
    get_claim_options,
    invalidate_review_caches,
)
from knowledge_hub_web.helpers import (
    format_label,
    format_timestamp,
    record_correlation_id,
    render_api_error,
    render_role_restriction_warning,
    status_badge_style,
)

VALID_DECISIONS = ["approve", "override", "request_more_information"]

STATUS_FILTER_OPTIONS = ["pending", "completed", "all"]

REVIEW_TAB_LABELS = {
    "queue": ":material/fact_check: Human Reviewer Queue",
    "audit": ":material/history: Case Audit Timeline",
    "eval": ":material/analytics: Evaluation Scorecard",
}


def _render_review_styles() -> None:
    st.html(
        """
        <style>
        .st-key-review_audit_tab_switcher button {
            min-height: 2.85rem;
            padding: 0.55rem 1.25rem;
        }
        .st-key-review_audit_tab_switcher button p {
            font-size: 1.05rem;
            font-weight: 600;
        }
        [class*="st-key-review_card_"] summary p {
            font-size: 1.15rem;
            font-weight: 600;
        }
        [class*="st-key-review_badges_"] .stBadge > span {
            min-height: 2.25rem;
            padding: 0.4rem 0.9rem;
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
        }
        [class*="st-key-review_badges_"] .stBadge p {
            font-size: 1.05rem;
            font-weight: 600;
            line-height: 1;
            margin: 0;
        }
        [class*="st-key-decision_"] button {
            min-height: 2.5rem;
        }
        </style>
        """
    )


def _format_review_tab(tab_key: str) -> str:
    return REVIEW_TAB_LABELS.get(tab_key, tab_key)


def _sync_review_tab() -> None:
    tab_keys = list(REVIEW_TAB_LABELS.keys())
    chosen = st.session_state.get("review_audit_tab_switcher")
    if chosen in REVIEW_TAB_LABELS:
        st.session_state["review_audit_tab"] = chosen
    else:
        st.session_state["review_audit_tab_switcher"] = st.session_state.get(
            "review_audit_tab",
            tab_keys[0],
        )


def _sync_status_filter() -> None:
    chosen = st.session_state.get("review_queue_status_switcher")
    if chosen in STATUS_FILTER_OPTIONS:
        st.session_state["review_queue_status"] = chosen
    else:
        st.session_state["review_queue_status_switcher"] = st.session_state.get(
            "review_queue_status",
            STATUS_FILTER_OPTIONS[0],
        )


@st.fragment
def _render_reviewer_queue(role: str) -> None:
    if "review_queue_status" not in st.session_state:
        st.session_state["review_queue_status"] = STATUS_FILTER_OPTIONS[0]

    active_status = str(st.session_state.get("review_queue_status", STATUS_FILTER_OPTIONS[0]))
    if active_status not in STATUS_FILTER_OPTIONS:
        active_status = STATUS_FILTER_OPTIONS[0]

    selected_status = st.segmented_control(
        "Filter queue by status",
        options=STATUS_FILTER_OPTIONS,
        default=active_status,
        format_func=format_label,
        selection_mode="single",
        label_visibility="collapsed",
        key="review_queue_status_switcher",
        on_change=_sync_status_filter,
    )
    if selected_status in STATUS_FILTER_OPTIONS:
        status_filter = str(selected_status)
    else:
        status_filter = active_status

    query_status: str | None = status_filter
    if status_filter == "all":
        query_status = None

    response = cached_list_reviews(role=role, status=query_status)
    record_correlation_id(response)

    if not response.get("ok"):
        render_api_error(response, "Failed to fetch reviews")
        return

    reviews: list[dict[str, Any]] = response.get("reviews", [])
    if not reviews:
        st.info("No reviews found.")
        return

    for review in reviews:
        review_id = str(review.get("review_id", ""))
        claim_id = str(review.get("claim_id", ""))
        status = str(review.get("status", ""))
        ai_rec = str(review.get("ai_recommendation", ""))
        summary = str(review.get("summary", "")).strip()
        created_text = format_timestamp(review.get("created_at"))

        status_color, status_icon = status_badge_style(status)
        ai_color, _ = status_badge_style(ai_rec)
        if ai_color == status_color:
            ai_color = "violet"

        expander_title = f"{review_id} — {claim_id}"
        with st.container(key=f"review_card_{review_id}"):
            with st.expander(expander_title, expanded=(status == "pending")):
                col_badges, col_time = st.columns([3, 2], vertical_alignment="center")
                with col_badges:
                    with st.container(
                        horizontal=True,
                        vertical_alignment="center",
                        key=f"review_badges_{review_id}",
                    ):
                        st.badge(f"Status: {format_label(status)}", icon=status_icon, color=status_color)
                        st.badge(f"AI: {format_label(ai_rec)}", icon=":material/psychology:", color=ai_color)
                with col_time:
                    st.caption(f"Created: {created_text}", text_alignment="right")

                if summary:
                    st.markdown("**Summary**")
                    st.write(summary)

                if status != "pending":
                    decision_text = format_label(review.get("decision"))
                    reviewer_text = str(review.get("reviewer_id") or "Unknown").strip()
                    reason_text = str(review.get("reason") or "").strip()
                    body_text = f"Reviewer: **{reviewer_text}**"
                    if reason_text:
                        body_text = f"Reviewer: **{reviewer_text}** — Reason: {reason_text}"
                    st.success(
                        body_text,
                        title=f"Decision: {decision_text}",
                        icon=":material/check_circle:",
                    )
                    continue

                with st.form(key=f"decision_form_{review_id}"):
                    col_decision, col_reviewer = st.columns([2, 1], vertical_alignment="top")
                    with col_decision:
                        decision = st.segmented_control(
                            "Decision",
                            options=VALID_DECISIONS,
                            default=VALID_DECISIONS[0],
                            format_func=format_label,
                            selection_mode="single",
                            width="stretch",
                            key=f"decision_{review_id}",
                        )
                    with col_reviewer:
                        reviewer_id = st.text_input(
                            "Reviewer ID",
                            value="reviewer-01",
                            required=True,
                            key=f"rev_id_{review_id}",
                        )
                    reason = st.text_area(
                        "Reason (required for override)",
                        placeholder="Provide justification...",
                        key=f"reason_{review_id}",
                    )
                    submitted = st.form_submit_button("Submit decision", type="primary")

                if submitted:
                    cleaned_reason: str | None = None
                    if reason.strip():
                        cleaned_reason = reason.strip()

                    if not decision:
                        st.warning("Please select a decision.")
                    elif decision == "override" and not cleaned_reason:
                        st.warning("Please provide a reason when overriding the AI recommendation.")
                    else:
                        res = submit_review_decision(
                            review_id=review_id,
                            decision=decision,
                            reviewer_id=reviewer_id.strip() or "reviewer-01",
                            role=role,
                            reason=cleaned_reason,
                        )
                        record_correlation_id(res)
                        if res.get("ok"):
                            invalidate_review_caches()
                            st.success(f"Decision `{format_label(decision)}` recorded for `{review_id}`.")
                            st.rerun()
                        else:
                            render_api_error(res, "Decision failed")


@st.fragment
def _render_audit_timeline(role: str) -> None:
    claim_options = get_claim_options(role=role)

    case_id = st.selectbox("Select case / claim ID", options=claim_options, index=0, key="audit_case_select")
    audit_response = cached_get_case_audit(case_id=case_id, role=role)
    record_correlation_id(audit_response)

    if not audit_response.get("ok"):
        render_api_error(audit_response, "Failed to load audit")
        return

    events = audit_response.get("events", [])
    if not events:
        st.info(f"No audit events recorded yet for `{case_id}`.")
        return

    for event in events:
        event_type = str(event.get("event_type", "unknown"))
        actor = str(event.get("actor", "system"))
        created_at = format_timestamp(event.get("created_at", ""))
        details = event.get("details", {})
        with st.container(border=True):
            col_event, col_meta = st.columns([3, 2], vertical_alignment="center")
            with col_event:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.badge(format_label(event_type), color="blue", icon=":material/event_note:")
                    st.caption(f"Actor: `{actor}`")
            with col_meta:
                st.caption(created_at, text_alignment="right")
            with st.expander("Event details", expanded=False):
                st.json(details)


def _render_eval_scorecard() -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RAG golden questions", "20", "18 answerable + 2 unanswerable", border=True, height="stretch")
    c2.metric("Retrieval gates", "Pass", "Recall@5 >= 0.70, MRR >= 0.50", border=True, height="stretch")
    c3.metric("Workflow scenarios", "8", "CLM-1004 E2E verified", border=True, height="stretch")
    c4.metric("Reliability cases", "5", "Validation & idempotency", border=True, height="stretch")


def render_review_audit_view(role: str) -> None:
    if role != "claims_reviewer":
        render_role_restriction_warning(
            "Human-in-the-loop review is restricted to the Claims Reviewer role. "
            "Switch to Claims Reviewer in the sidebar to view and act on the reviewer queue."
        )
        return

    tab_keys = list(REVIEW_TAB_LABELS.keys())
    if "review_audit_tab" not in st.session_state:
        st.session_state["review_audit_tab"] = tab_keys[0]

    active_tab = str(st.session_state.get("review_audit_tab", tab_keys[0]))
    if active_tab not in REVIEW_TAB_LABELS:
        active_tab = tab_keys[0]

    _render_review_styles()
    selected_tab = st.segmented_control(
        "Review and audit sections",
        options=tab_keys,
        default=active_tab,
        format_func=_format_review_tab,
        selection_mode="single",
        label_visibility="collapsed",
        width="stretch",
        key="review_audit_tab_switcher",
        on_change=_sync_review_tab,
    )
    if selected_tab in REVIEW_TAB_LABELS:
        active_tab = str(selected_tab)

    st.space("small")

    if active_tab == "queue":
        _render_reviewer_queue(role=role)
    elif active_tab == "audit":
        _render_audit_timeline(role=role)
    else:
        _render_eval_scorecard()