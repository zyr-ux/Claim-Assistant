import uuid
from typing import Any

import streamlit as st

from claim_assistant_web.api_client import (
    append_thread_message,
    create_thread,
    get_thread_messages,
    stream_preliminary_assessment,
    submit_claim_for_review,
    update_thread_meta,
)
from claim_assistant_web.cache import (
    cached_get_claim,
    cached_list_reviews,
    get_claim_options,
    invalidate_review_caches,
)
from claim_assistant_web.components.citations import (
    format_inline_citations,
    inject_citation_styles,
    render_citations,
)
from claim_assistant_web.helpers import (
    format_label,
    format_timestamp,
    record_correlation_id,
    render_api_error,
    render_header_title,
    render_role_restriction_warning,
    status_badge_style,
)

STREAM_STEPS = [
    ("claim_loaded", "Load claim"),
    ("policy_checked", "Check policy coverage"),
    ("evidence_retrieved", "Retrieve SOP evidence"),
    ("estimate_calculated", "Calculate repair estimate"),
    ("specialists_completed", "Coordinate specialist assessment"),
    ("review_required", "Ready for human review"),
]

_STEP_LABELS = dict(STREAM_STEPS)


_format_label = format_label
_status_badge_style = status_badge_style


def _format_amount(currency: str, value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{currency} {value:,.0f}"
    return f"{currency} {value}"


def _merge_stream_state(events: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    all_citations: list[dict[str, Any]] = []
    for event in events:
        update = event.get("update")
        if not isinstance(update, dict):
            continue
        for key, value in update.items():
            if key == "citations" and isinstance(value, list):
                all_citations = value
            else:
                merged[key] = value
    if all_citations:
        merged["citations"] = all_citations
    return merged


def _effective_claim_status(
    claim_detail: dict[str, Any],
    submitted_review: dict[str, Any] | None = None,
) -> str:
    if submitted_review is not None:
        rev_status = str(submitted_review.get("status", "")).strip().lower()
        decision = str(submitted_review.get("decision") or "").strip().lower()
        if rev_status != "pending" and decision:
            if decision == "approve":
                return "approved"
            if decision == "reject":
                return "rejected"
            return decision
        if rev_status == "pending":
            return "under_review"
    return str(claim_detail.get("claim_status", "unknown"))


def _render_claim_record_card(
    claim_id: str,
    claim_detail: dict[str, Any],
    submitted_review: dict[str, Any] | None = None,
) -> None:
    status_raw = _effective_claim_status(claim_detail, submitted_review)
    severity_raw = str(claim_detail.get("severity", "unknown"))
    damage_raw = str(claim_detail.get("damage_type", "unknown"))
    policy_number = str(claim_detail.get("policy_number", "—"))
    description = str(claim_detail.get("reported_description", "")).strip()

    status_color, status_icon = _status_badge_style(status_raw)

    with st.container(border=True):
        col_title, col_badges = st.columns([3, 2], vertical_alignment="center")
        with col_title:
            st.markdown(f"#### Claim record — `{claim_id}`")
        with col_badges:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge(_format_label(status_raw), icon=status_icon, color=status_color)
                st.badge(f"Severity: {_format_label(severity_raw)}", color="gray")

        col_policy, col_damage, col_severity, col_status = st.columns(4)
        with col_policy:
            st.caption("Policy")
            st.markdown(f"**`{policy_number}`**")
        with col_damage:
            st.caption("Damage type")
            st.markdown(f"**{_format_label(damage_raw)}**")
        with col_severity:
            st.caption("Severity")
            st.markdown(f"**{_format_label(severity_raw)}**")
        with col_status:
            st.caption("Status")
            st.markdown(f"**{_format_label(status_raw)}**")

        if description:
            st.caption("Reported description")
            st.write(description)


def _find_submitted_review(
    claim_id: str, thread_id: str, role: str, assessment_id: str | None
) -> dict[str, Any] | None:
    response = cached_list_reviews(role=role, status=None)
    if not response.get("ok"):
        return None
    reviews = response.get("reviews", [])
    for review in reviews:
        if review.get("thread_id") != thread_id or review.get("claim_id") != claim_id:
            continue
        if review.get("assessment_id") == assessment_id or (
            assessment_id is None and review.get("assessment_id") == thread_id
        ):
            return review
    return None


def _render_workflow_progress(
    events_list: list[str],
    submitted_review: dict[str, Any] | None = None,
) -> None:
    if not events_list:
        return
    with st.container(border=True):
        st.markdown("#### Workflow progress")
        with st.container(horizontal=True, vertical_alignment="center"):
            for event_key, label in STREAM_STEPS:
                if submitted_review and event_key == "review_required":
                    continue
                if event_key in events_list:
                    st.badge(label, icon=":material/check_circle:", color="green")
                else:
                    st.badge(label, icon=":material/radio_button_unchecked:", color="gray")
            if submitted_review:
                review_status = str(submitted_review.get("status", "pending"))
                _, rev_icon = _status_badge_style(review_status)
                st.badge(
                    f"Submitted for human review ({_format_label(review_status)})",
                    icon=rev_icon,
                    color="green",
                )
        if not submitted_review:
            st.caption("Not yet submitted for human review.")


def _render_human_review_decision(submitted_review: dict[str, Any]) -> None:
    status = str(submitted_review.get("status", "")).strip().lower()
    decision = str(submitted_review.get("decision") or "").strip()
    if status == "pending" or not decision:
        return

    decision_color, decision_icon = _status_badge_style(decision)
    reviewer_text = str(submitted_review.get("reviewer_id") or "Unknown").strip()
    reason_text = str(submitted_review.get("reason") or "").strip()
    decided_at = submitted_review.get("decided_at") or submitted_review.get("updated_at")

    with st.container(border=True):
        st.markdown("#### Human review decision")
        st.markdown(f"### :{decision_color}[{decision_icon} {_format_label(decision)}]")
        meta_parts = [f"Reviewer: **{reviewer_text}**"]
        if decided_at:
            meta_parts.append(f"Decided: {format_timestamp(decided_at)}")
        st.caption(" | ".join(meta_parts))
        if reason_text:
            st.write(f"**Reason:** {reason_text}")


def _render_assessment_cards(state: dict[str, Any]) -> None:
    inject_citation_styles()
    citations = state.get("citations", [])
    recommendation = str(state.get("recommendation", "unknown"))
    summary = str(state.get("summary", "")).strip()
    rec_color, rec_icon = _status_badge_style(recommendation)

    with st.container(border=True):
        st.markdown("#### :material/psychology: AI recommendation")
        st.markdown(f"### :{rec_color}[{rec_icon} {_format_label(recommendation)}]")
        if summary:
            formatted_summary, has_summary_citations = format_inline_citations(
                summary,
                citations,
                message_key="assessment",
            )
            st.markdown(formatted_summary, unsafe_allow_html=has_summary_citations)

    col_policy, col_evidence, col_estimate = st.columns(3)

    with col_policy:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/verified_user: Policy coverage")
            policy_check = state.get("policy_check") or {}
            policy_findings = state.get("policy_findings") or {}
            coverage = str(policy_check.get("coverage_result", "unknown"))
            cov_color, cov_icon = _status_badge_style(coverage)
            st.badge(_format_label(coverage), icon=cov_icon, color=cov_color)
            if policy_findings.get("finding"):
                formatted_policy, has_policy_citations = format_inline_citations(
                    str(policy_findings["finding"]),
                    citations,
                    message_key="assessment",
                )
                st.markdown(formatted_policy, unsafe_allow_html=has_policy_citations)

    with col_evidence:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/fact_check: Evidence & SOP")
            evidence_findings = state.get("evidence_findings") or {}
            if "evidence_missing" in evidence_findings:
                missing = evidence_findings.get("evidence_missing") or []
            else:
                claim = state.get("claim") or {}
                missing = claim.get("evidence_missing") or []
            st.metric("Missing items", len(missing))
            if missing:
                st.warning(f"Missing: {', '.join(missing)}", icon=":material/warning:")
            if evidence_findings.get("finding"):
                formatted_evidence, has_evidence_citations = format_inline_citations(
                    str(evidence_findings["finding"]),
                    citations,
                    message_key="assessment",
                )
                st.markdown(formatted_evidence, unsafe_allow_html=has_evidence_citations)

    with col_estimate:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/payments: Repair estimate")
            estimate = state.get("estimate") or {}
            if estimate.get("ok"):
                currency = str(estimate.get("currency", "INR"))
                total = estimate.get("total", 0)
                st.metric("Indicative total", _format_amount(currency, total))
                parts = estimate.get("parts_subtotal")
                if parts is None:
                    parts = estimate.get("parts_cost", 0)
                labour = estimate.get("labour_cost", 0)
                tax = estimate.get("tax", 0)
                st.caption(
                    f"Parts: {_format_amount(currency, parts)} | "
                    f"Labour: {_format_amount(currency, labour)} | "
                    f"Tax: {_format_amount(currency, tax)}"
                )
            else:
                st.caption("No repair estimate available.")

    render_citations(citations, message_key="assessment")


def _set_claim_preset(widget_key: str, claim_id: str) -> None:
    st.session_state[f"claim_select_{widget_key}"] = claim_id


def render_assessment_view(thread: dict[str, Any], role: str) -> None:
    if role != "claims_officer":
        render_role_restriction_warning(
            "Claim assessments are restricted to the Claims Officer role. "
            "Switch to Claims Officer in the sidebar to run or view claim assessments."
        )
        return

    thread_id = str(thread.get("thread_id", ""))
    widget_key = thread_id or "draft_assess"

    saved_messages: list[dict[str, Any]] = []
    if thread_id:
        messages_res = get_thread_messages(thread_id, role=role)
        if messages_res.get("ok"):
            saved_messages = messages_res.get("messages", [])
        else:
            render_api_error(messages_res, "Failed to load thread messages")
    latest_assessment: dict[str, Any] | None = None
    for msg in saved_messages:
        if msg.get("sender") == "assessment":
            latest_assessment = msg

    if latest_assessment is not None:
        payload = latest_assessment.get("payload", {})
        assessed_state = payload.get("state", {})
        assessment_id = assessed_state.get("assessment_id")
        events_list = payload.get("events", [])
        assessed_claim_id = str(payload.get("claim_id") or thread.get("claim_id") or "CLM-1004")

        render_header_title(str(thread.get("title") or f"{assessed_claim_id} — Assessment"))

        submitted_review = _find_submitted_review(
            claim_id=assessed_claim_id,
            thread_id=thread_id,
            role=role,
            assessment_id=assessment_id,
        )

        claim_detail = cached_get_claim(claim_id=assessed_claim_id, role=role)
        if claim_detail.get("ok"):
            _render_claim_record_card(
                assessed_claim_id,
                claim_detail,
                submitted_review=submitted_review,
            )
        elif claim_detail.get("error_code"):
            render_api_error(claim_detail, "Failed to load claim")

        _render_workflow_progress(events_list, submitted_review=submitted_review)
        if submitted_review is not None:
            _render_human_review_decision(submitted_review)
        _render_assessment_cards(assessed_state)

        if submitted_review is None:
            with st.container(border=True):
                st.markdown("#### Submit for human review")
                default_idem_key = f"idem-{assessed_claim_id}-{assessment_id or thread_id}"
                col_idem, col_submit = st.columns([3, 1], vertical_alignment="bottom")
                with col_idem:
                    idem_key = st.text_input(
                        "Idempotency key", value=default_idem_key, key=f"idem_{assessment_id or thread_id}"
                    )
                with col_submit:
                    submit_clicked = st.button(
                        "Submit for review",
                        icon=":material/send:",
                        type="primary",
                        width="stretch",
                        key=f"submit_review_{thread_id}",
                    )

                if submit_clicked:
                    res = submit_claim_for_review(
                        claim_id=assessed_claim_id,
                        thread_id=thread_id,
                        ai_recommendation=str(assessed_state.get("recommendation", "needs_review")),
                        summary=str(assessed_state.get("summary", "")),
                        idempotency_key=idem_key.strip() or f"idem-{uuid.uuid4().hex[:6]}",
                        role=role,
                        assessment_id=assessment_id,
                    )
                    record_correlation_id(res)
                    if res.get("ok"):
                        invalidate_review_caches()
                        review = res.get("review", {})
                        st.toast(
                            f"Submitted for human review: {review.get('review_id')} ({review.get('status')})",
                            icon=":material/check_circle:",
                        )
                        st.rerun()
                    else:
                        render_api_error(res, "Submit failed")
        return

    render_header_title("Claim lookup & preliminary assessment", truncate=False)

    claim_options = get_claim_options(role=role)

    default_claim = thread.get("claim_id") or "CLM-1004"
    default_index = 0
    if default_claim in claim_options:
        default_index = claim_options.index(default_claim)

    col_select, col_presets = st.columns([2, 3], vertical_alignment="top")
    with col_select:
        with st.container(gap="small"):
            st.markdown("Select claim ID")
            selected_claim = st.selectbox(
                "Select claim ID",
                options=claim_options,
                index=default_index,
                label_visibility="collapsed",
                key=f"claim_select_{widget_key}",
            )
    with col_presets:
        with st.container(gap="small"):
            st.markdown("Quick demo presets")
            with st.container(horizontal=True):
                st.button(
                    "CLM-1004 (Hero)",
                    icon=":material/star:",
                    key=f"preset_1004_{widget_key}",
                    on_click=_set_claim_preset,
                    args=(widget_key, "CLM-1004"),
                )
                st.button(
                    "CLM-1001 (HITL)",
                    icon=":material/person_check:",
                    key=f"preset_1001_{widget_key}",
                    on_click=_set_claim_preset,
                    args=(widget_key, "CLM-1001"),
                )
                st.button(
                    "CLM-1007 (Cancelled)",
                    icon=":material/cancel:",
                    key=f"preset_1007_{widget_key}",
                    on_click=_set_claim_preset,
                    args=(widget_key, "CLM-1007"),
                )

    claim_detail = cached_get_claim(claim_id=selected_claim, role=role)
    if claim_detail.get("ok"):
        _render_claim_record_card(selected_claim, claim_detail)
    elif claim_detail.get("error_code"):
        render_api_error(claim_detail, "Failed to load claim")

    if st.button(
        "Run preliminary assessment",
        icon=":material/play_arrow:",
        type="primary",
        key=f"run_assess_{widget_key}",
    ):
        if not thread_id:
            created = create_thread(
                mode="assessment",
                role=role,
                title=f"{selected_claim} — Assessment",
                claim_id=selected_claim,
            )
            if not created.get("ok"):
                render_api_error(created, "Failed to create thread")
                return
            thread_id = str(created["thread_id"])
            st.session_state["active_thread_id"] = thread_id
        else:
            update_thread_meta(
                thread_id=thread_id,
                role=role,
                title=f"{selected_claim} — Assessment",
                claim_id=selected_claim,
            )
        progress_box = st.status(f"Running LangGraph assessment for {selected_claim}...", expanded=True)
        seen_events: list[str] = []
        collected_events: list[dict[str, Any]] = []
        stream_error: str | None = None

        for event in stream_preliminary_assessment(
            claim_id=selected_claim,
            thread_id=thread_id,
            role=role,
        ):
            record_correlation_id(event)
            collected_events.append(event)
            event_name = str(event.get("event", ""))
            seen_events.append(event_name)
            if event_name == "failed":
                stream_error = str(event.get("error", event.get("error_code", "Assessment failed")))
                progress_box.write(f"Failed: {stream_error}")
            else:
                step_label = _STEP_LABELS.get(event_name, event_name)
                progress_box.write(f"Completed: **{step_label}** (`{event.get('node', '')}`)")

        if stream_error:
            progress_box.update(label="Assessment failed", state="error")
            st.error(stream_error)
        else:
            progress_box.update(label="Preliminary assessment complete", state="complete")
            merged_state = _merge_stream_state(collected_events)
            append_thread_message(
                thread_id=thread_id,
                sender="assessment",
                content=f"Preliminary assessment for {selected_claim}: {merged_state.get('recommendation', '')}",
                role=role,
                payload={
                    "claim_id": selected_claim,
                    "events": seen_events,
                    "state": merged_state,
                },
            )
            st.rerun()
