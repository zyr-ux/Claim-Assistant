import json
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from claim_assistant.agents.assessment_agent.assessment_graph import build_claim_graph
from claim_assistant.agents.assessment_agent.review_flow import run_preliminary_assessment
from claim_assistant.config.settings import EVALUATION_DATA_DIR
from claim_assistant.services.claim_service import assess_claim
from claim_assistant.services.knowledge_service import query_knowledge_base
from claim_assistant.services.review_service import (
    get_case_audit_timeline,
    submit_claim_for_review,
    submit_review_decision,
)
from claim_assistant.tools.claims import get_claim_details
from claim_assistant.tools.estimates import calculate_repair_estimate
from claim_assistant.tools.knowledge import search_knowledge
from claim_assistant.tools.policy import lookup_policy_coverage


def _stub_empty_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
    del kwargs
    return []


def test_tool_evaluation_suite_10_cases() -> None:
    cases_path = EVALUATION_DATA_DIR / "tool_test_cases.json"
    with cases_path.open("r", encoding="utf-8") as file:
        tool_cases = json.load(file)
    assert len(tool_cases) == 7

    for case in tool_cases:
        tool_name = case["tool"]
        tool_input = case["input"]
        expected = case["expected"]

        if tool_name == "get_claim_details":
            res = get_claim_details(**tool_input)
            if expected == "success":
                assert res["ok"] is True
            else:
                assert res["ok"] is False
                assert res["error_code"] == expected
        elif tool_name == "lookup_policy_coverage":
            res = lookup_policy_coverage(**tool_input)
            assert res["ok"] is True
            assert res["coverage_result"] == expected
        elif tool_name == "calculate_repair_estimate":
            res = calculate_repair_estimate(**tool_input)
            if expected == "deterministic_total":
                assert res["ok"] is True
                assert res["total"] > 0
            else:
                assert res["ok"] is False

    empty_claim = get_claim_details("   ")
    assert empty_claim["ok"] is False
    assert empty_claim["error_code"] == "INVALID_INPUT"

    empty_search = search_knowledge("")
    assert empty_search["ok"] is False
    assert empty_search["error_code"] == "INVALID_INPUT"

    unknown_policy = lookup_policy_coverage("POLICY-9999", "2026-01-01", "windscreen")
    assert unknown_policy["ok"] is False


def test_graph_routing_8_scenarios(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    scenarios_path = EVALUATION_DATA_DIR / "claim_workflow_scenarios.json"
    with scenarios_path.open("r", encoding="utf-8") as file:
        scenarios = json.load(file)
    assert len(scenarios) == 8

    db = tmp_path / "eval_routing.db"
    graph = build_claim_graph(checkpointer=MemorySaver())

    expected_recommendations = {
        "AG-01": "request_more_information",
        "AG-02": "reject",
        "AG-03": "request_more_information",
        "AG-04": "reject",
        "AG-05": "request_more_information",
        "AG-06": "reject",
        "AG-07": "reject",
        "AG-08": "request_more_information",
    }

    for scenario in scenarios:
        scenario_id = str(scenario["scenario_id"])
        claim_id = str(scenario["claim_id"])
        result = run_preliminary_assessment(
            claim_id=claim_id,
            thread_id=f"eval-{scenario_id}",
            graph=graph,
            db_path=db,
        )
        assert result["recommendation"] == expected_recommendations[scenario_id]


def test_reliability_and_failure_5_cases(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    db = tmp_path / "eval_reliability.db"

    bad_claim = assess_claim(claim_id=" ", thread_id="t-rel-1", db_path=db)
    assert bad_claim["ok"] is False
    assert bad_claim["error_code"] == "INVALID_INPUT"

    bad_query = query_knowledge_base(" ")
    assert bad_query["ok"] is False
    assert bad_query["error_code"] == "INVALID_INPUT"

    bad_decision = submit_review_decision(
        review_id="REV-NONE",
        thread_id="t-rel-2",
        decision="auto_approve",
        reviewer_id="rev-1",
        db_path=db,
    )
    assert bad_decision["ok"] is False
    assert bad_decision["error_code"] == "INVALID_DECISION"

    retired_decision = submit_review_decision(
        review_id="REV-NONE",
        thread_id="t-rel-3",
        decision="override",
        reviewer_id="rev-1",
        reason="",
        db_path=db,
    )
    assert retired_decision["ok"] is False
    assert retired_decision["error_code"] == "INVALID_DECISION"

    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    assessment = assess_claim("CLM-1004", "t-rel-4", db_path=db)
    rev_one = submit_claim_for_review(
        claim_id="CLM-1004",
        thread_id="t-rel-4",
        ai_recommendation=assessment["recommendation"],
        summary=assessment["summary"],
        idempotency_key="idem-rel-1004",
        db_path=db,
    )
    rev_two = submit_claim_for_review(
        claim_id="CLM-1004",
        thread_id="t-rel-4",
        ai_recommendation=assessment["recommendation"],
        summary=assessment["summary"],
        idempotency_key="idem-rel-1004",
        db_path=db,
    )
    assert rev_one["ok"] is True
    assert rev_one["review"]["review_id"] == rev_two["review"]["review_id"]


def test_end_to_end_clm_1004_verification(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", _stub_empty_retrieve)
    db = tmp_path / "eval_clm_1004.db"
    graph = build_claim_graph(checkpointer=MemorySaver())
    thread_id = "e2e-clm-1004"

    assessment = assess_claim(
        claim_id="CLM-1004",
        thread_id=thread_id,
        role="claims_officer",
        graph=graph,
        db_path=db,
    )
    assert assessment["ok"] is True
    assert assessment["claim"]["policy_number"] == "POLICY-5004"
    assert assessment["policy_check"]["coverage_result"] == "needs_review"
    assert assessment["estimate"]["ok"] is True
    assert assessment["estimate"]["total"] > 0
    assert assessment["recommendation"] == "request_more_information"

    review = submit_claim_for_review(
        claim_id="CLM-1004",
        thread_id=thread_id,
        ai_recommendation=assessment["recommendation"],
        summary=assessment["summary"],
        idempotency_key="idem-e2e-1004",
        db_path=db,
        graph=graph,
    )
    assert review["ok"] is True

    timeline = get_case_audit_timeline("CLM-1004", db_path=db)
    assert len(timeline) == 2
    assert timeline[0]["event_type"] == "preliminary_assessment"
    assert timeline[1]["event_type"] == "review_requested"
