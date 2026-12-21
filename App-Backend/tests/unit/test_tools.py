from claim_assistant.tools.claims import get_claim_details
from claim_assistant.tools.estimates import calculate_repair_estimate
from claim_assistant.tools.knowledge import search_knowledge
from claim_assistant.tools.policy import lookup_policy_coverage


def test_get_claim_details_normal_and_not_found() -> None:
    found = get_claim_details("CLM-1001")
    assert found["ok"] is True
    assert found["policy_number"] == "POLICY-5001"

    missing = get_claim_details("CLM-9999")
    assert missing["ok"] is False
    assert missing["error_code"] == "CLAIM_NOT_FOUND"


def test_lookup_policy_coverage_rules() -> None:
    comp = lookup_policy_coverage("POLICY-5001", "2026-02-10", "windscreen")
    assert comp["ok"] is True
    assert comp["coverage_result"] == "needs_review"

    tp = lookup_policy_coverage("POLICY-5002", "2026-03-18", "front_bumper")
    assert tp["ok"] is True
    assert tp["coverage_result"] == "not_covered"
    assert "TP-OWN-001" in tp["rule_ids"]

    expired = lookup_policy_coverage("POLICY-5001", "2025-01-01", "windscreen")
    assert expired["ok"] is True
    assert expired["coverage_result"] == "not_covered"
    assert "PERIOD-001" in expired["rule_ids"]

    engine = lookup_policy_coverage("POLICY-5009", "2026-09-11", "engine_failure")
    assert engine["ok"] is True
    assert engine["coverage_result"] == "not_covered"
    assert "WEAR-001" in engine["rule_ids"]

    theft = lookup_policy_coverage("POLICY-5008", "2026-08-03", "theft")
    assert theft["ok"] is True
    assert theft["coverage_result"] == "needs_review"
    assert "THEFT-001" in theft["rule_ids"]

    fire = lookup_policy_coverage("POLICY-5010", "2026-11-02", "fire_damage")
    assert fire["ok"] is True
    assert fire["coverage_result"] == "needs_review"
    assert "FIRE-001" in fire["rule_ids"]


def test_search_knowledge_invalid_input() -> None:
    bad = search_knowledge("   ")
    assert bad["ok"] is False
    assert bad["error_code"] == "INVALID_INPUT"


def test_calculate_repair_estimate_normal_and_invalid() -> None:
    est = calculate_repair_estimate("windscreen", "sedan", "minor")
    assert est["ok"] is True
    assert est["total"] > 0
    assert est["currency"] == "INR"

    bad = calculate_repair_estimate("rocket_thruster", "sedan", "minor")
    assert bad["ok"] is False
    assert bad["error_code"] == "UNKNOWN_DAMAGE_TYPE"
