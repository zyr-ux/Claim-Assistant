import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from claim_assistant_web import cache
from claim_assistant_web.components.citations import format_inline_citations
from claim_assistant_web.thread_store import append_thread_message, create_thread
from claim_assistant_web.views.chat_view import _resolve_future_result, _run_streaming_chat_job

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "claim_assistant_web" / "app.py")


def test_cache_does_not_cache_error_responses(monkeypatch: Any) -> None:
    cache._cached_list_claims_ok.clear()
    calls = {"count": 0}

    def _fake_list_claims(role: str) -> dict[str, Any]:
        del role
        calls["count"] += 1
        if calls["count"] == 1:
            return {"ok": False, "error_code": "CONNECTION_ERROR", "message": "offline"}
        return {"ok": True, "claims": [{"claim_id": "CLM-1004"}]}

    monkeypatch.setattr(cache, "list_claims", _fake_list_claims)

    first = cache.cached_list_claims(role="claims_officer")
    second = cache.cached_list_claims(role="claims_officer")

    assert first["ok"] is False
    assert second["ok"] is True
    assert calls["count"] == 2
    cache._cached_list_claims_ok.clear()


def test_app_renders_and_assessment_presets_work(tmp_path: Path, monkeypatch: Any) -> None:
    db_path = tmp_path / "threads_history.db"
    monkeypatch.setattr("claim_assistant_web.thread_store.UI_DB_PATH", db_path)
    create_thread(mode="assessment", role="claims_officer", title="Saved Assessment", db_path=db_path)

    with (
        patch("claim_assistant_web.cache.check_health", return_value={"ok": True, "status": "ok"}),
        patch(
            "claim_assistant_web.cache.list_claims",
            return_value={
                "ok": True,
                "claims": [
                    {"claim_id": "CLM-1004"},
                    {"claim_id": "CLM-1001"},
                    {"claim_id": "CLM-1007"},
                ],
            },
        ),
        patch(
            "claim_assistant_web.cache.get_claim",
            return_value={
                "ok": True,
                "policy_number": "POL-001",
                "damage_type": "windscreen",
                "severity": "minor",
                "claim_status": "open",
                "reported_description": "Cracked front windscreen.",
            },
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        assert at.session_state["active_role"] == "claims_officer"
        assert at.session_state["active_view"] == "chat"
        assert at.session_state["active_thread_id"] == ""

        at.sidebar.button[1].click().run()
        assert not at.exception
        assert at.session_state["active_view"] == "assessment"
        for cap in at.caption:
            assert "Assessment Thread:" not in cap.value

        at.button(key="preset_1001_draft_assess").click().run()
        assert not at.exception
        assert at.session_state["claim_select_draft_assess"] == "CLM-1001"

        at.sidebar.segmented_control(key="role_switcher").set_value(None).run()
        assert not at.exception
        assert at.session_state["active_role"] == "claims_officer"


def test_assessment_view_renders_saved_assessment_results(tmp_path: Path, monkeypatch: Any) -> None:
    db_path = tmp_path / "threads_history.db"
    monkeypatch.setattr("claim_assistant_web.thread_store.UI_DB_PATH", db_path)
    created = create_thread(
        mode="assessment",
        role="claims_officer",
        title="CLM-1004 — Assessment",
        claim_id="CLM-1004",
        db_path=db_path,
    )
    thread_id = str(created["thread_id"])
    append_thread_message(
        thread_id=thread_id,
        sender="assessment",
        content="Preliminary assessment for CLM-1004: approve",
        payload={
            "claim_id": "CLM-1004",
            "events": ["claim_loaded", "policy_checked", "evidence_retrieved", "estimate_calculated"],
            "state": {
                "recommendation": "approve",
                "summary": "Front bumper collision is covered under policy [1].",
                "policy_check": {"coverage_result": "covered", "rule_ids": ["POL-R1"]},
                "policy_findings": {"finding": "Covered with standard deductible [1]."},
                "evidence_findings": {
                    "evidence_present": ["photos", "police_report"],
                    "evidence_missing": [],
                    "finding": "All required SOP evidence is present.",
                },
                "estimate": {
                    "ok": True,
                    "currency": "INR",
                    "total": 18500,
                    "parts_cost": 12000,
                    "labour_cost": 4500,
                    "tax": 2000,
                },
                "citations": [
                    {
                        "index": 1,
                        "document_id": "POL-001",
                        "title": "Auto Comprehensive Policy",
                        "source_type": "policy",
                        "snippet": "Covers front bumper damage.",
                    }
                ],
            },
        },
        db_path=db_path,
    )

    with (
        patch("claim_assistant_web.cache.check_health", return_value={"ok": True, "status": "ok"}),
        patch(
            "claim_assistant_web.cache.list_claims",
            return_value={"ok": True, "claims": [{"claim_id": "CLM-1004"}]},
        ),
        patch(
            "claim_assistant_web.cache.list_reviews",
            return_value={
                "ok": True,
                "reviews": [
                    {
                        "review_id": "REV-1004",
                        "claim_id": "CLM-1004",
                        "thread_id": thread_id,
                        "status": "pending",
                    }
                ],
            },
        ),
        patch(
            "claim_assistant_web.cache.get_claim",
            return_value={
                "ok": True,
                "policy_number": "POLICY-5004",
                "damage_type": "front_bumper",
                "severity": "moderate",
                "claim_status": "under_review",
                "reported_description": "Front bumper damaged in a low-speed collision",
            },
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.button(key=f"open_{thread_id}").click().run()
        assert not at.exception
        assert at.session_state["active_view"] == "assessment"
        assert at.subheader[0].value == "CLM-1004 — Assessment"
        assert len(at.selectbox) == 0
        assert len(at.main.text_input) == 0
        found_submitted = False
        for md in at.markdown:
            assert "Ready for human review" not in md.value
            if "Submitted for human review (Pending)" in md.value:
                found_submitted = True
        assert found_submitted
        assert len(at.info) == 0
        for cap in at.caption:
            assert not cap.value.startswith("Rules:")
            assert not cap.value.startswith("Present:")
        found_rec = False
        for md in at.markdown:
            if "Approve" in md.value:
                found_rec = True
                break
        assert found_rec


def test_reviewer_queue_restricted_to_claims_reviewer(tmp_path: Path, monkeypatch: Any) -> None:
    db_path = tmp_path / "threads_history.db"
    monkeypatch.setattr("claim_assistant_web.thread_store.UI_DB_PATH", db_path)

    sample_reviews = {
        "ok": True,
        "reviews": [
            {
                "review_id": "REV-1001",
                "claim_id": "CLM-1002",
                "status": "pending",
                "ai_recommendation": "needs_review",
                "summary": "Needs human review.",
                "thread_id": "assess-1",
                "created_at": "2026-12-18T00:00:00Z",
            }
        ],
    }

    with (
        patch("claim_assistant_web.cache.check_health", return_value={"ok": True, "status": "ok"}),
        patch("claim_assistant_web.cache.list_reviews", return_value=sample_reviews),
        patch("claim_assistant_web.cache.list_claims", return_value={"ok": True, "claims": [{"claim_id": "CLM-1002"}]}),
        patch("claim_assistant_web.cache.get_case_audit", return_value={"ok": True, "events": []}),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.button[2].click().run()
        assert not at.exception
        assert at.session_state["active_view"] == "review_audit"
        assert at.session_state["active_role"] == "claims_officer"
        assert len(at.warning) == 1
        assert "Claims Reviewer" in at.warning[0].value
        assert len(at.main.segmented_control) == 0
        assert len(at.text_area) == 0

        at.sidebar.segmented_control(key="role_switcher").set_value("claims_reviewer").run()
        assert not at.exception
        assert at.session_state["active_role"] == "claims_reviewer"
        assert len(at.main.segmented_control(key="review_audit_tab_switcher").options) == 3
        assert len(at.text_area) == 1
        for cap in at.caption:
            assert "Thread:" not in cap.value

        at.main.segmented_control(key="review_audit_tab_switcher").set_value(None).run()
        assert not at.exception
        assert at.session_state["review_audit_tab"] == "queue"

        at.main.segmented_control(key="review_audit_tab_switcher").set_value("audit").run()
        assert not at.exception
        assert at.session_state["review_audit_tab"] == "audit"
        assert len(at.selectbox) == 1

        at.main.segmented_control(key="review_audit_tab_switcher").set_value("eval").run()
        assert not at.exception
        assert at.session_state["review_audit_tab"] == "eval"
        assert len(at.metric) == 4


def test_assessment_view_restricted_to_claims_officer(tmp_path: Path, monkeypatch: Any) -> None:
    db_path = tmp_path / "threads_history.db"
    monkeypatch.setattr("claim_assistant_web.thread_store.UI_DB_PATH", db_path)

    with (
        patch("claim_assistant_web.cache.check_health", return_value={"ok": True, "status": "ok"}),
        patch("claim_assistant_web.cache.list_claims", return_value={"ok": True, "claims": [{"claim_id": "CLM-1004"}]}),
        patch(
            "claim_assistant_web.cache.get_claim",
            return_value={
                "ok": True,
                "policy_number": "POL-001",
                "damage_type": "front_bumper",
                "severity": "moderate",
                "claim_status": "open",
                "reported_description": "Front bumper damaged.",
            },
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.button[1].click().run()
        at.sidebar.segmented_control(key="role_switcher").set_value("claims_reviewer").run()
        assert not at.exception
        assert at.session_state["active_view"] == "assessment"
        assert at.session_state["active_role"] == "claims_reviewer"
        assert len(at.warning) == 1
        assert "Claims Officer" in at.warning[0].value
        assert len(at.selectbox) == 0

        at.sidebar.segmented_control(key="role_switcher").set_value("claims_officer").run()
        assert not at.exception
        assert at.session_state["active_role"] == "claims_officer"
        assert len(at.selectbox) == 1


def test_assessment_view_renders_completed_human_review_decision(tmp_path: Path, monkeypatch: Any) -> None:
    cache.invalidate_review_caches()
    db_path = tmp_path / "threads_history.db"
    monkeypatch.setattr("claim_assistant_web.thread_store.UI_DB_PATH", db_path)
    created = create_thread(
        mode="assessment",
        role="claims_officer",
        title="CLM-1002 — Assessment",
        claim_id="CLM-1002",
        db_path=db_path,
    )
    thread_id = str(created["thread_id"])
    append_thread_message(
        thread_id=thread_id,
        sender="assessment",
        content="Preliminary assessment for CLM-1002: needs_review",
        payload={
            "claim_id": "CLM-1002",
            "events": ["claim_loaded", "policy_checked", "evidence_retrieved", "estimate_calculated"],
            "state": {
                "recommendation": "needs_review",
                "summary": "Needs human review.",
                "policy_check": {"coverage_result": "not_covered", "rule_ids": []},
                "policy_findings": {"finding": "Not covered."},
                "evidence_findings": {"evidence_present": [], "evidence_missing": [], "finding": "Complete."},
                "estimate": {"ok": True, "currency": "INR", "total": 29500},
                "citations": [],
            },
        },
        db_path=db_path,
    )

    with (
        patch("claim_assistant_web.cache.check_health", return_value={"ok": True, "status": "ok"}),
        patch("claim_assistant_web.cache.list_claims", return_value={"ok": True, "claims": [{"claim_id": "CLM-1002"}]}),
        patch(
            "claim_assistant_web.cache.list_reviews",
            return_value={
                "ok": True,
                "reviews": [
                    {
                        "review_id": "REV-A1D159A6",
                        "claim_id": "CLM-1002",
                        "thread_id": thread_id,
                        "status": "completed",
                        "decision": "approve",
                        "reviewer_id": "sid",
                        "reason": None,
                    }
                ],
            },
        ),
        patch(
            "claim_assistant_web.cache.get_claim",
            return_value={
                "ok": True,
                "policy_number": "POLICY-5002",
                "damage_type": "front_bumper",
                "severity": "moderate",
                "claim_status": "under_review",
                "reported_description": "Front bumper damaged.",
            },
        ),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.button(key=f"open_{thread_id}").click().run()
        assert not at.exception
        found_decision_heading = False
        found_approve = False
        found_approved_status = False
        for md in at.markdown:
            if "Human review decision" in md.value:
                found_decision_heading = True
            if "Approve" in md.value:
                found_approve = True
            if "Approved" in md.value:
                found_approved_status = True
            assert "Reason:" not in md.value
        assert found_decision_heading
        assert found_approve
        assert found_approved_status
        found_reviewer = False
        for cap in at.caption:
            if "Reviewer: **sid**" in cap.value:
                found_reviewer = True
        assert found_reviewer


def test_format_inline_citations_replaces_numbered_markers_and_escapes_html() -> None:
    citations = [
        {
            "index": 1,
            "document_id": "POL-001",
            "title": "Comprehensive Motor Policy",
            "source_type": "policy",
            "section": "Section 1",
            "page": 2,
            "snippet": "Covers <script>alert(1)</script> accidental loss.",
        },
        {
            "index": 2,
            "document_id": "POL-001",
            "title": "Comprehensive Motor Policy",
            "source_type": "policy",
            "section": "Section 2",
            "page": 3,
            "snippet": "Own-damage collision cover.",
        },
    ]
    text = "Rule [1] and collision [2] and unknown [9]."

    formatted, has_inline = format_inline_citations(text, citations, message_key="m1")

    assert has_inline is True
    assert 'href="#kh-cite-m1-1" data-cite-target="kh-cite-m1-1">[1]</a></sup>' in formatted
    assert 'href="#kh-cite-m1-2" data-cite-target="kh-cite-m1-2">[2]</a></sup>' in formatted
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in formatted
    assert "[9]" in formatted


def test_format_inline_citations_handles_empty_or_unmatched_citations() -> None:
    text = "No citations here [1]."

    formatted_empty, has_inline_empty = format_inline_citations(text, [])
    assert has_inline_empty is False
    assert formatted_empty == text

    formatted_unmatched, has_inline_unmatched = format_inline_citations(
        text,
        [
            {
                "index": 2,
                "document_id": "SOP-002",
                "title": "Claims SOP",
                "source_type": "sop",
                "snippet": "Check photos.",
            }
        ],
    )
    assert has_inline_unmatched is False
    assert formatted_unmatched == text


def test_resolve_future_result_handles_worker_exception() -> None:
    class _FailingFuture:
        def result(self) -> dict[str, Any]:
            raise RuntimeError("boom")

    resolved = _resolve_future_result(_FailingFuture())
    assert resolved["ok"] is False
    assert resolved["error_code"] == "QUERY_ERROR"


def test_chat_view_renders_inline_superscript_citations(tmp_path: Path, monkeypatch: Any) -> None:
    db_path = tmp_path / "threads_history.db"
    monkeypatch.setattr("claim_assistant_web.thread_store.UI_DB_PATH", db_path)
    created = create_thread(mode="chat", role="claims_officer", title="Policy Chat", db_path=db_path)
    thread_id = str(created["thread_id"])
    append_thread_message(
        thread_id=thread_id,
        sender="assistant",
        content="Binding policy rule [1].",
        payload={
            "citations": [
                {
                    "index": 1,
                    "document_id": "POL-001",
                    "title": "Comprehensive Motor Policy",
                    "source_type": "policy",
                    "section": "Section 1",
                    "snippet": "Covers accidental loss.",
                }
            ]
        },
        db_path=db_path,
    )

    with patch("claim_assistant_web.cache.check_health", return_value={"ok": True, "status": "ok"}):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.button(key=f"open_{thread_id}").click().run()
        assert not at.exception
        found_inline_sup = False
        found_detail_sup = False
        for md in at.markdown:
            if 'class="kh-cite-link"' in md.value and "[1]</a></sup>" in md.value:
                found_inline_sup = True
            if 'class="kh-cite-ref"' in md.value and '<sup class="kh-cite-sup">[1]</sup>' in md.value:
                found_detail_sup = True
        assert found_inline_sup
        assert found_detail_sup


def test_run_streaming_chat_job_collects_steps_and_handles_failure(monkeypatch: Any) -> None:
    def _ok_stream(**kwargs: Any) -> Any:
        del kwargs
        yield {"event": "step", "label": "Checked input guardrails", "detail": ""}
        yield {"event": "tool_call", "label": "Using `tool_search_knowledge`", "detail": "Query: `glass`"}
        yield {
            "event": "completed",
            "answer": "Windscreen is covered.",
            "citations": [],
            "retrieved_count": 2,
            "correlation_id": "corr-1",
        }

    monkeypatch.setattr("claim_assistant_web.views.chat_view.stream_knowledge_query", _ok_stream)
    steps: list[dict[str, str]] = []
    res = _run_streaming_chat_job(
        question="Is glass covered?",
        role="claims_officer",
        session_id="t-1",
        source_types=["policy"],
        top_k=5,
        steps=steps,
        steps_lock=threading.Lock(),
        started_at=0.0,
    )
    assert res["ok"] is True
    assert res["answer"] == "Windscreen is covered."
    assert len(res["steps"]) == 2
    assert res["steps"][1]["label"] == "Using `tool_search_knowledge`"

    def _fail_stream(**kwargs: Any) -> Any:
        del kwargs
        yield {"event": "step", "label": "Checked input guardrails", "detail": ""}
        yield {"event": "failed", "error_code": "CONNECTION_ERROR", "error": "offline"}

    monkeypatch.setattr("claim_assistant_web.views.chat_view.stream_knowledge_query", _fail_stream)
    fail_res = _run_streaming_chat_job(
        question="Is glass covered?",
        role="claims_officer",
        session_id="t-1",
        source_types=["policy"],
        top_k=5,
        steps=[],
        steps_lock=threading.Lock(),
        started_at=0.0,
    )
    assert fail_res["ok"] is False
    assert fail_res["error_code"] == "CONNECTION_ERROR"
    assert len(fail_res["steps"]) == 1


def test_chat_view_renders_saved_thinking_steps(tmp_path: Path, monkeypatch: Any) -> None:
    db_path = tmp_path / "threads_history.db"
    monkeypatch.setattr("claim_assistant_web.thread_store.UI_DB_PATH", db_path)
    created = create_thread(mode="chat", role="claims_officer", title="Tool Steps Chat", db_path=db_path)
    thread_id = str(created["thread_id"])
    append_thread_message(
        thread_id=thread_id,
        sender="assistant",
        content="Windscreen damage is covered.",
        payload={
            "citations": [],
            "seconds": 2,
            "steps": [
                {"label": "Checked input guardrails", "detail": ""},
                {"label": "Using `tool_search_knowledge`", "detail": "Query: `windscreen`"},
            ],
        },
        db_path=db_path,
    )

    with patch("claim_assistant_web.cache.check_health", return_value={"ok": True, "status": "ok"}):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.button(key=f"open_{thread_id}").click().run()
        assert not at.exception
        status_labels = []
        for s in at.status:
            status_labels.append(s.label)
        assert "Thought for 2 seconds" in status_labels
        assert "Using `tool_search_knowledge`" in status_labels
