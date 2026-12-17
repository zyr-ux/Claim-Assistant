from pathlib import Path
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from knowledge_hub_web import cache
from knowledge_hub_web.thread_store import append_thread_message, create_thread

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "knowledge_hub_web" / "app.py")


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
    db_path = tmp_path / "ui_threads.db"
    monkeypatch.setattr("knowledge_hub_web.thread_store.UI_DB_PATH", db_path)
    create_thread(mode="assessment", role="claims_officer", title="Saved Assessment", db_path=db_path)

    with (
        patch("knowledge_hub_web.cache.check_health", return_value={"ok": True, "status": "ok"}),
        patch(
            "knowledge_hub_web.cache.list_claims",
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
            "knowledge_hub_web.cache.get_claim",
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
    db_path = tmp_path / "ui_threads.db"
    monkeypatch.setattr("knowledge_hub_web.thread_store.UI_DB_PATH", db_path)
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
                "summary": "Front bumper collision is covered under policy.",
                "policy_check": {"coverage_result": "covered", "rule_ids": ["POL-R1"]},
                "policy_findings": {"finding": "Covered with standard deductible."},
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
                        "document_id": "POL-001",
                        "title": "Auto Comprehensive Policy",
                        "snippet": "Covers front bumper damage.",
                    }
                ],
            },
        },
        db_path=db_path,
    )

    with (
        patch("knowledge_hub_web.cache.check_health", return_value={"ok": True, "status": "ok"}),
        patch(
            "knowledge_hub_web.cache.list_claims",
            return_value={"ok": True, "claims": [{"claim_id": "CLM-1004"}]},
        ),
        patch(
            "knowledge_hub_web.cache.get_claim",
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
        assert at.text_input(key=f"idem_{thread_id}").value == f"idem-CLM-1004-{thread_id}"
