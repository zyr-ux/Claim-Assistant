from typing import Any

import streamlit as st

from claim_assistant_web.api_client import ingest_documents, run_evaluation
from claim_assistant_web.cache import (
    cached_get_evaluation_scorecard,
    invalidate_evaluation_cache,
)
from claim_assistant_web.helpers import (
    format_timestamp,
    record_correlation_id,
    render_api_error,
)


def _format_score(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


@st.fragment
def render_evaluation_view(role: str) -> None:
    response = cached_get_evaluation_scorecard(role=role)
    record_correlation_id(response)

    if not response.get("ok"):
        render_api_error(response, "Failed to load evaluation scorecard")
        return

    golden = response.get("golden_questions", {})
    total_q = golden.get("total", 20)
    answerable_q = golden.get("answerable", 18)
    unanswerable_q = golden.get("unanswerable", 2)
    evaluated_at = response.get("evaluated_at")

    col_header, col_ingest, col_action = st.columns([2, 1, 1], vertical_alignment="center")
    with col_header:
        if evaluated_at:
            st.caption(
                f"Last evaluated: {format_timestamp(evaluated_at)} "
                f"({total_q} questions: {answerable_q} answerable, {unanswerable_q} unanswerable)"
            )
        else:
            st.caption("No evaluation run saved yet. Click Run evaluation to compute metrics on the golden dataset.")
    with col_ingest:
        ingest_clicked = st.button("Re-ingest corpus", width="stretch", key="eval_reingest_btn")
    with col_action:
        run_clicked = st.button("Run evaluation", type="primary", width="stretch", key="run_rag_eval_btn")

    if ingest_clicked:
        with st.spinner("Indexing corpus..."):
            ingest_res = ingest_documents(role=role)
        record_correlation_id(ingest_res)
        if ingest_res.get("ok"):
            st.success(f"Indexed {ingest_res.get('indexed_chunks', 0)} chunks.")
        else:
            render_api_error(ingest_res, "Ingest failed")

    if run_clicked:
        with st.spinner("Running evaluation on golden questions..."):
            run_res = run_evaluation(role=role, top_k=5)
        record_correlation_id(run_res)
        if run_res.get("ok"):
            invalidate_evaluation_cache()
            st.success("Evaluation completed and scorecard updated.")
            st.rerun()
        else:
            render_api_error(run_res, "Evaluation failed")

    metrics = response.get("metrics") or {
        **response.get("retrieval_metrics", {}),
        **response.get("ragas_metrics", {}),
    }
    counts = response.get("metric_question_counts", {})
    top_k = response.get("top_k", 5)
    st.markdown("**Document retrieval**")
    if "metric_question_counts" in response:
        st.caption(f"Unique documents from the top {top_k} retrieved chunks, ranked by first appearance.")
    retrieval_cards = (
        ("precision_at_k", f"Precision@{top_k}", "Relevant documents as a fraction of the cutoff."),
        ("recall_at_k", f"Recall@{top_k}", "Fraction of expected documents found."),
        ("ndcg_at_k", f"nDCG@{top_k}", "Rewards ranking relevant documents higher."),
        ("mrr_at_k", f"MRR@{top_k}", "Rewards finding the first relevant document sooner."),
    )
    for column, (key, label, help_text) in zip(st.columns(4), retrieval_cards, strict=True):
        column.metric(label, _format_score(metrics.get(key)), help=help_text, border=True, height="stretch")

    st.markdown("**Answer quality**")
    answer_cards = (
        ("faithfulness", "Faithfulness", "Whether the answer is supported by the retrieved context."),
        ("answer_correctness", "Answer correctness", "Whether the answer agrees with the golden reference."),
    )
    for column, (key, label, help_text) in zip(st.columns(2), answer_cards, strict=True):
        column.metric(label, _format_score(metrics.get(key)), help=help_text, border=True, height="stretch")
        if key in counts:
            column.caption(f"Scored on {counts[key]} of {answerable_q} answerable questions.")

    workflow_count = response.get("workflow_scenarios", 8)
    reliability_count = response.get("reliability_cases", 5)

    st.markdown("**Dataset & Suite Coverage**")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "RAG golden questions",
        str(total_q),
        f"{answerable_q} answerable + {unanswerable_q} unanswerable",
        border=True,
        height="stretch",
    )
    c2.metric("Workflow scenarios", str(workflow_count), "CLM-1004 E2E verified", border=True, height="stretch")
    c3.metric("Reliability cases", str(reliability_count), "Validation & idempotency", border=True, height="stretch")

    per_question = response.get("per_question", [])
    if per_question:
        with st.expander("Per-question evaluation details", expanded=False):
            st.dataframe(
                per_question, width="stretch", hide_index=True, alt="Retrieval and answer scores for each question."
            )
