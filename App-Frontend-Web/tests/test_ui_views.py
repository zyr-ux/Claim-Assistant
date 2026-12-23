import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from claim_assistant_web import cache
from claim_assistant_web.components.citations import format_inline_citations
from claim_assistant_web.views.chat_view import _resolve_future_result, _run_streaming_chat_job

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "claim_assistant_web" / "app.py")


class _FakeThreadStore:
    def __init__(self) -> None:
        self.threads: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self._counter = 0

    def create_thread(
        self,
        mode: str,
        role: str = "claims_officer",
        title: str | None = None,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        self._counter += 1
        prefix = "chat"
        default_title = "New Policy Chat"
        if mode == "assessment":
            prefix = "assess"
            default_title = "New Claim Assessment"
        thread_id = f"{prefix}-{self._counter}"
        item: dict[str, Any] = {
            "thread_id": thread_id,
            "mode": mode,
            "title": title or default_title,
            "role": role,
            "claim_id": claim_id,
        }
        self.threads[thread_id] = item
        self.messages[thread_id] = []
        result: dict[str, Any] = dict(item)
        result["ok"] = True
        return result

    def list_threads(self, role: str = "claims_officer", limit: int = 30) -> dict[str, Any]:
        del role
        items = list(self.threads.values())[:limit]
        return {"ok": True, "threads": items}

    def get_thread(self, thread_id: str, role: str = "claims_officer") -> dict[str, Any]:
        del role
        item = self.threads.get(thread_id)
        if item is None:
            return {"ok": False, "error_code": "THREAD_NOT_FOUND", "message": "Thread not found"}
        result = dict(item)
        result["ok"] = True
        return result

    def update_thread_meta(
        self,
        thread_id: str,
        role: str = "claims_officer",
        title: str | None = None,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        del role
        item = self.threads.get(thread_id)
        if item is None:
            return {"ok": False, "error_code": "THREAD_NOT_FOUND", "message": "Thread not found"}
        if title is not None:
            item["title"] = title
        if claim_id is not None:
            item["claim_id"] = claim_id
        result = dict(item)
        result["ok"] = True
        return result

    def delete_thread(self, thread_id: str, role: str = "claims_officer") -> dict[str, Any]:
        del role
        self.threads.pop(thread_id, None)
        self.messages.pop(thread_id, None)
        return {"ok": True, "deleted": True, "thread_id": thread_id}

    def get_thread_messages(self, thread_id: str, role: str = "claims_officer") -> dict[str, Any]:
        del role
        return {"ok": True, "messages": list(self.messages.get(thread_id, []))}

    def append_thread_message(
        self,
        thread_id: str,
        sender: str,
        content: str,
        role: str = "claims_officer",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del role
        payload_data: dict[str, Any] = {}
        if payload is not None:
            payload_data = payload
        msg = {
            "id": len(self.messages.get(thread_id, [])) + 1,
            "thread_id": thread_id,
            "sender": sender,
            "content": content,
            "payload": payload_data,
        }
        self.messages.setdefault(thread_id, []).append(msg)
        result = dict(msg)
        result["ok"] = True
        return result


def _patch_fake_threads(monkeypatch: Any) -> _FakeThreadStore:
    store = _FakeThreadStore()
    monkeypatch.setattr("claim_assistant_web.api_client.list_threads", store.list_threads)
    monkeypatch.setattr("claim_assistant_web.api_client.create_thread", store.create_thread)
    monkeypatch.setattr("claim_assistant_web.api_client.get_thread", store.get_thread)
    monkeypatch.setattr("claim_assistant_web.api_client.update_thread_meta", store.update_thread_meta)
    monkeypatch.setattr("claim_assistant_web.api_client.delete_thread", store.delete_thread)
    monkeypatch.setattr("claim_assistant_web.api_client.get_thread_messages", store.get_thread_messages)
    monkeypatch.setattr("claim_assistant_web.api_client.append_thread_message", store.append_thread_message)
    monkeypatch.setattr("claim_assistant_web.components.sidebar.list_threads", store.list_threads)
    monkeypatch.setattr("claim_assistant_web.components.sidebar.delete_thread", store.delete_thread)
    monkeypatch.setattr("claim_assistant_web.views.chat_view.create_thread", store.create_thread)
    monkeypatch.setattr("claim_assistant_web.views.chat_view.update_thread_meta", store.update_thread_meta)
    monkeypatch.setattr("claim_assistant_web.views.chat_view.get_thread_messages", store.get_thread_messages)
    monkeypatch.setattr("claim_assistant_web.views.chat_view.append_thread_message", store.append_thread_message)
    monkeypatch.setattr("claim_assistant_web.views.assessment_view.create_thread", store.create_thread)
    monkeypatch.setattr("claim_assistant_web.views.assessment_view.update_thread_meta", store.update_thread_meta)
    monkeypatch.setattr("claim_assistant_web.views.assessment_view.get_thread_messages", store.get_thread_messages)
    monkeypatch.setattr("claim_assistant_web.views.assessment_view.append_thread_message", store.append_thread_message)
    return store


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


def test_app_renders_and_assessment_presets_work(monkeypatch: Any) -> None:
    store = _patch_fake_threads(monkeypatch)
    store.create_thread(mode="assessment", role="claims_officer", title="Saved Assessment")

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


def test_assessment_view_renders_saved_assessment_results(monkeypatch: Any) -> None:
    store = _patch_fake_threads(monkeypatch)
    created = store.create_thread(
        mode="assessment",
        role="claims_officer",
        title="CLM-1004 — Assessment",
        claim_id="CLM-1004",
    )
    thread_id = str(created["thread_id"])
    store.append_thread_message(
        thread_id=thread_id,
        sender="assessment",
        content="Preliminary assessment for CLM-1004: approve",
        payload={
            "claim_id": "CLM-1004",
            "events": ["claim_loaded", "policy_checked", "evidence_retrieved", "estimate_calculated"],
            "state": {
                "assessment_id": "assessment-current",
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
                        "review_id": "REV-OLDER",
                        "claim_id": "CLM-1004",
                        "thread_id": thread_id,
                        "assessment_id": "assessment-older",
                        "status": "completed",
                        "decision": "reject",
                    },
                    {
                        "review_id": "REV-1004",
                        "claim_id": "CLM-1004",
                        "thread_id": thread_id,
                        "assessment_id": "assessment-current",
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
        patch("claim_assistant_web.views.assessment_view.render_header_title") as mock_header_title,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.sidebar.button(key=f"open_{thread_id}").click().run()
        assert not at.exception
        assert at.session_state["active_view"] == "assessment"
        mock_header_title.assert_called_with("CLM-1004 — Assessment")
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


def test_reviewer_queue_restricted_to_claims_reviewer(monkeypatch: Any) -> None:
    _patch_fake_threads(monkeypatch)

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
        patch(
            "claim_assistant_web.cache.get_evaluation_scorecard",
            return_value={
                "ok": True,
                "golden_questions": {"total": 20, "answerable": 18, "unanswerable": 2},
                "top_k": 3,
                "metrics": {
                    "precision_at_k": 0.85,
                    "recall_at_k": 0.90,
                    "ndcg_at_k": 0.75,
                    "mrr_at_k": 0.95,
                    "faithfulness": 0.80,
                    "answer_correctness": 0.70,
                },
                "workflow_scenarios": 8,
                "reliability_cases": 5,
            },
        ),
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
        assert len(at.main.segmented_control(key="review_audit_tab_switcher").options) == 2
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

        at.sidebar.button(key="nav_evaluation").click().run()
        assert not at.exception
        assert at.session_state["active_view"] == "evaluation"
        assert {metric.label: metric.value for metric in at.metric[:6]} == {
            "Precision@3": "0.85",
            "Recall@3": "0.90",
            "nDCG@3": "0.75",
            "MRR@3": "0.95",
            "Faithfulness": "0.80",
            "Answer correctness": "0.70",
        }


def test_assessment_view_restricted_to_claims_officer(monkeypatch: Any) -> None:
    _patch_fake_threads(monkeypatch)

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


def test_assessment_view_renders_completed_human_review_decision(monkeypatch: Any) -> None:
    cache.invalidate_review_caches()
    store = _patch_fake_threads(monkeypatch)
    created = store.create_thread(
        mode="assessment",
        role="claims_officer",
        title="CLM-1002 — Assessment",
        claim_id="CLM-1002",
    )
    thread_id = str(created["thread_id"])
    store.append_thread_message(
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


def test_chat_view_renders_inline_superscript_citations(monkeypatch: Any) -> None:
    store = _patch_fake_threads(monkeypatch)
    created = store.create_thread(mode="chat", role="claims_officer", title="Policy Chat")
    thread_id = str(created["thread_id"])
    store.append_thread_message(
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


def test_chat_view_renders_saved_thinking_steps(monkeypatch: Any) -> None:
    store = _patch_fake_threads(monkeypatch)
    created = store.create_thread(mode="chat", role="claims_officer", title="Tool Steps Chat")
    thread_id = str(created["thread_id"])
    store.append_thread_message(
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
