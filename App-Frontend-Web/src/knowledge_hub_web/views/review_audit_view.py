from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import submit_review_decision
from knowledge_hub_web.cache import (
    cached_get_case_audit,
    cached_list_reviews,
    get_claim_options,
    invalidate_review_caches,
)
from knowledge_hub_web.helpers import record_correlation_id, render_api_error

VALID_DECISIONS = ["approve", "override", "request_more_information"]


@st.fragment
def _render_reviewer_queue(role: str) -> None:
    st.markdown("### Human Reviewer Queue")
    status_filter = st.selectbox(
        "Filter Queue by Status",
        options=["pending", "completed", "all"],
        index=0,
        key="review_queue_status",
    )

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
        st.info(f"No reviews found for filter `{status_filter}`.")
        return

    for review in reviews:
        review_id = str(review.get("review_id", ""))
        claim_id = str(review.get("claim_id", ""))
        status = str(review.get("status", ""))
        ai_rec = str(review.get("ai_recommendation", ""))
        summary = str(review.get("summary", ""))

        expander_title = f"{review_id} | Claim: {claim_id} | Status: {status} | AI: {ai_rec}"
        with st.expander(expander_title, expanded=(status == "pending")):
            st.write(f"**Summary:** {summary}")
            st.caption(f"Thread: `{review.get('thread_id')}` | Created: `{review.get('created_at')}`")

            if status != "pending":
                st.success(
                    f"Decision: `{review.get('decision')}` by `{review.get('reviewer_id')}` "
                    f"(Reason: {review.get('reason') or 'None'})"
                )
                continue

            if role != "claims_reviewer":
                st.warning("Switch the top Role Switcher to `Claims Reviewer` to submit a review decision.")

            with st.form(key=f"decision_form_{review_id}"):
                decision = st.segmented_control(
                    "Decision",
                    options=VALID_DECISIONS,
                    default=VALID_DECISIONS[0],
                    selection_mode="single",
                    key=f"decision_{review_id}",
                )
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
                submitted = st.form_submit_button("Submit Decision", type="primary")

            if submitted:
                if not decision:
                    st.warning("Please select a decision.")
                else:
                    cleaned_reason: str | None = None
                    if reason.strip():
                        cleaned_reason = reason.strip()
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
                        st.success(f"Decision `{decision}` recorded for `{review_id}`.")
                        st.rerun()
                    else:
                        render_api_error(res, "Decision failed")


@st.fragment
def _render_audit_timeline(role: str) -> None:
    st.markdown("### Case Audit Timeline")
    claim_options = get_claim_options(role=role)

    case_id = st.selectbox("Select Case / Claim ID", options=claim_options, index=0, key="audit_case_select")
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
        event_type = event.get("event_type", "unknown")
        actor = event.get("actor", "system")
        created_at = event.get("created_at", "")
        details = event.get("details", {})
        with st.container(border=True):
            st.markdown(f"**`{event_type}`** — Actor: `{actor}`")
            st.caption(created_at)
            st.json(details)


def _render_eval_scorecard() -> None:
    st.markdown("### Evaluation & Regression Scorecard")
    st.caption("Summary of automated test suites in `App-Backend/tests/evaluation/`.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RAG Golden Questions", "20", "18 answerable + 2 unanswerable")
    c2.metric("Retrieval Gates", "Pass", "Recall@5 >= 0.70, MRR >= 0.50")
    c3.metric("Workflow Scenarios", "8", "CLM-1004 E2E verified")
    c4.metric("Reliability Cases", "5", "Validation & idempotency")


def render_review_audit_view(role: str) -> None:
    tab_queue, tab_audit, tab_eval = st.tabs(
        ["Human Reviewer Queue", "Case Audit Timeline", "Evaluation Scorecard"],
        on_change="rerun",
    )
    if tab_queue.open:
        with tab_queue:
            _render_reviewer_queue(role=role)
    if tab_audit.open:
        with tab_audit:
            _render_audit_timeline(role=role)
    if tab_eval.open:
        with tab_eval:
            _render_eval_scorecard()
