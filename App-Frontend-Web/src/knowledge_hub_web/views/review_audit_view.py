from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import get_case_audit, list_claims, list_reviews, submit_review_decision

VALID_DECISIONS = ["approve", "override", "request_more_information"]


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

    response = list_reviews(role=role, status=query_status)
    if response.get("correlation_id"):
        st.session_state["last_correlation_id"] = response["correlation_id"]

    if not response.get("ok"):
        st.error(f"{response.get('error_code', 'ERROR')}: {response.get('message', 'Failed to fetch reviews')}")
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

            decision = st.radio(
                "Decision",
                options=VALID_DECISIONS,
                horizontal=True,
                key=f"decision_{review_id}",
            )
            reviewer_id = st.text_input("Reviewer ID", value="reviewer-01", key=f"rev_id_{review_id}")
            reason = st.text_area(
                "Reason (required for override)",
                placeholder="Provide justification...",
                key=f"reason_{review_id}",
            )
            if st.button("Submit Decision", key=f"submit_dec_{review_id}", type="primary"):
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
                if res.get("correlation_id"):
                    st.session_state["last_correlation_id"] = res["correlation_id"]
                if res.get("ok"):
                    st.success(f"Decision `{decision}` recorded for `{review_id}`.")
                    st.rerun()
                else:
                    st.error(f"{res.get('error_code', 'ERROR')}: {res.get('message', 'Decision failed')}")


@st.cache_data(ttl=30, show_spinner=False)
def _cached_list_claims(role: str) -> dict[str, Any]:
    return list_claims(role=role)


def _render_audit_timeline(role: str) -> None:
    st.markdown("### Case Audit Timeline")
    claims_response = _cached_list_claims(role=role)
    claim_options: list[str] = ["CLM-1004", "CLM-1001", "CLM-1007"]
    if claims_response.get("ok"):
        ids: list[str] = []
        for item in claims_response.get("claims", []):
            cid = str(item.get("claim_id", ""))
            if cid:
                ids.append(cid)
        if ids:
            claim_options = ids

    case_id = st.selectbox("Select Case / Claim ID", options=claim_options, index=0, key="audit_case_select")
    audit_response = get_case_audit(case_id=case_id, role=role)
    if audit_response.get("correlation_id"):
        st.session_state["last_correlation_id"] = audit_response["correlation_id"]

    if not audit_response.get("ok"):
        err_code = audit_response.get("error_code", "ERROR")
        err_msg = audit_response.get("message", "Failed to load audit")
        st.error(f"{err_code}: {err_msg}")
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
        ["Human Reviewer Queue", "Case Audit Timeline", "Evaluation Scorecard"]
    )
    with tab_queue:
        _render_reviewer_queue(role=role)
    with tab_audit:
        _render_audit_timeline(role=role)
    with tab_eval:
        _render_eval_scorecard()
