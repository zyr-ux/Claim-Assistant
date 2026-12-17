import uuid
from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import (
    get_claim,
    list_claims,
    stream_preliminary_assessment,
    submit_claim_for_review,
)
from knowledge_hub_web.thread_store import (
    append_thread_message,
    create_thread,
    get_thread_messages,
    update_thread_meta,
)

STREAM_STEPS = [
    ("claim_loaded", "Load Claim"),
    ("policy_checked", "Check Policy Coverage"),
    ("evidence_retrieved", "Retrieve SOP Evidence"),
    ("estimate_calculated", "Calculate Repair Estimate"),
    ("specialists_completed", "Coordinate Specialist Assessment"),
    ("review_required", "Ready for Human Review"),
]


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


def _render_assessment_cards(state: dict[str, Any]) -> None:
    recommendation = str(state.get("recommendation", "unknown"))
    summary = str(state.get("summary", ""))
    st.markdown(f"**AI Recommendation:** `{recommendation}`")
    if summary:
        st.info(summary)

    col_policy, col_evidence, col_estimate = st.columns(3)

    with col_policy:
        st.markdown("#### Policy Coverage")
        policy_check = state.get("policy_check") or {}
        policy_findings = state.get("policy_findings") or {}
        coverage = policy_check.get("coverage_result", "unknown")
        st.metric("Coverage Result", str(coverage))
        rule_ids = policy_check.get("rule_ids", [])
        if rule_ids:
            st.caption(f"Rules: `{', '.join(rule_ids)}`")
        if policy_findings.get("finding"):
            st.write(policy_findings["finding"])

    with col_evidence:
        st.markdown("#### Evidence & SOP")
        evidence_findings = state.get("evidence_findings") or {}
        present = evidence_findings.get("evidence_present", [])
        missing = evidence_findings.get("evidence_missing", [])
        st.metric("Missing Items", len(missing))
        if present:
            st.caption(f"Present: `{', '.join(present)}`")
        if missing:
            st.warning(f"Missing: {', '.join(missing)}")
        if evidence_findings.get("finding"):
            st.write(evidence_findings["finding"])

    with col_estimate:
        st.markdown("#### Repair Estimate")
        estimate = state.get("estimate") or {}
        if estimate.get("ok"):
            currency = estimate.get("currency", "INR")
            total = estimate.get("total", 0)
            st.metric("Indicative Total", f"{currency} {total}")
            parts = estimate.get("parts_cost", 0)
            labour = estimate.get("labour_cost", 0)
            tax = estimate.get("tax", 0)
            st.caption(f"Parts: {parts} | Labour: {labour} | Tax: {tax}")
        else:
            st.caption("No repair estimate available.")

    citations = state.get("citations", [])
    if citations:
        with st.expander(f"Assessment Citations ({len(citations)})", expanded=False):
            for citation in citations:
                doc_id = citation.get("document_id", "unknown")
                title = citation.get("title", "Untitled")
                snippet = citation.get("snippet", "")
                st.markdown(f"- **`{doc_id}`** ({title}): {snippet}")


@st.cache_data(ttl=30, show_spinner=False)
def _cached_list_claims(role: str) -> dict[str, Any]:
    return list_claims(role=role)


def render_assessment_view(thread: dict[str, Any], role: str) -> None:
    thread_id = str(thread.get("thread_id", ""))
    widget_key = thread_id or "draft_assess"
    display_thread_id = thread_id or "New (unsaved)"
    st.subheader("Claim Lookup & Preliminary Assessment")
    st.caption(f"Assessment Thread: `{display_thread_id}`")

    claims_response = _cached_list_claims(role=role)
    claim_options: list[str] = ["CLM-1004", "CLM-1001", "CLM-1007"]
    if claims_response.get("ok"):
        loaded_ids: list[str] = []
        for item in claims_response.get("claims", []):
            cid = str(item.get("claim_id", ""))
            if cid:
                loaded_ids.append(cid)
        if loaded_ids:
            claim_options = loaded_ids

    default_claim = thread.get("claim_id") or "CLM-1004"
    default_index = 0
    if default_claim in claim_options:
        default_index = claim_options.index(default_claim)

    col_select, col_presets = st.columns([2, 3])
    with col_select:
        selected_claim = st.selectbox(
            "Select Claim ID",
            options=claim_options,
            index=default_index,
            key=f"claim_select_{widget_key}",
        )
    with col_presets:
        st.caption("Quick Demo Presets:")
        p1, p2, p3 = st.columns(3)
        if p1.button("CLM-1004 (Hero)", key=f"preset_1004_{widget_key}"):
            selected_claim = "CLM-1004"
            st.session_state[f"claim_select_{widget_key}"] = "CLM-1004"
        if p2.button("CLM-1001 (HITL)", key=f"preset_1001_{widget_key}"):
            selected_claim = "CLM-1001"
            st.session_state[f"claim_select_{widget_key}"] = "CLM-1001"
        if p3.button("CLM-1007 (Cancelled)", key=f"preset_1007_{widget_key}"):
            selected_claim = "CLM-1007"
            st.session_state[f"claim_select_{widget_key}"] = "CLM-1007"

    claim_detail = get_claim(claim_id=selected_claim, role=role)
    if claim_detail.get("ok"):
        with st.expander(f"Claim Record — {selected_claim}", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Policy", str(claim_detail.get("policy_number", "")))
            c2.metric("Damage", str(claim_detail.get("damage_type", "")))
            c3.metric("Severity", str(claim_detail.get("severity", "")))
            c4.metric("Status", str(claim_detail.get("claim_status", "")))
            st.write(claim_detail.get("reported_description", ""))
    elif claim_detail.get("error_code"):
        st.error(f"{claim_detail['error_code']}: {claim_detail.get('message', 'Failed to load claim')}")

    if st.button("Run Preliminary Assessment (Streaming)", type="primary", key=f"run_assess_{widget_key}"):
        if not thread_id:
            created = create_thread(
                mode="assessment",
                role=role,
                title=f"{selected_claim} — Assessment",
                claim_id=selected_claim,
            )
            thread_id = str(created["thread_id"])
            st.session_state["active_thread_id"] = thread_id
        else:
            update_thread_meta(
                thread_id=thread_id,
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
            if event.get("correlation_id"):
                st.session_state["last_correlation_id"] = event["correlation_id"]
            collected_events.append(event)
            event_name = str(event.get("event", ""))
            seen_events.append(event_name)
            if event_name == "failed":
                stream_error = str(event.get("error", event.get("error_code", "Assessment failed")))
                progress_box.write(f"Failed: {stream_error}")
            else:
                progress_box.write(f"Completed step: `{event_name}` (node: `{event.get('node', '')}`)")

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
                payload={
                    "claim_id": selected_claim,
                    "events": seen_events,
                    "state": merged_state,
                },
            )
            st.rerun()

    saved_messages: list[dict[str, Any]] = []
    if thread_id:
        saved_messages = get_thread_messages(thread_id)
    latest_assessment: dict[str, Any] | None = None
    for msg in saved_messages:
        if msg.get("sender") == "assessment":
            latest_assessment = msg

    if latest_assessment is None:
        return

    payload = latest_assessment.get("payload", {})
    assessed_state = payload.get("state", {})
    events_list = payload.get("events", [])
    assessed_claim_id = str(payload.get("claim_id", selected_claim))

    st.divider()
    if events_list:
        step_badges: list[str] = []
        for event_key, label in STREAM_STEPS:
            if event_key in events_list:
                step_badges.append(f"[x] {label}")
        if step_badges:
            st.caption("Workflow Progress: " + " -> ".join(step_badges))

    _render_assessment_cards(assessed_state)

    st.divider()
    st.markdown("#### Submit for Human Review")
    default_idem_key = f"idem-{assessed_claim_id}-{thread_id}"
    idem_key = st.text_input("Idempotency Key", value=default_idem_key, key=f"idem_{thread_id}")

    if st.button("Submit for Review", key=f"submit_review_{thread_id}"):
        res = submit_claim_for_review(
            claim_id=assessed_claim_id,
            thread_id=thread_id,
            ai_recommendation=str(assessed_state.get("recommendation", "needs_review")),
            summary=str(assessed_state.get("summary", "")),
            idempotency_key=idem_key.strip() or f"idem-{uuid.uuid4().hex[:6]}",
            role=role,
        )
        if res.get("correlation_id"):
            st.session_state["last_correlation_id"] = res["correlation_id"]
        if res.get("ok"):
            review = res.get("review", {})
            st.success(f"Review Request `{review.get('review_id')}` status: `{review.get('status')}`")
        else:
            st.error(f"{res.get('error_code', 'ERROR')}: {res.get('message', 'Submit failed')}")
