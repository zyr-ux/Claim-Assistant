import time
from datetime import date
from pathlib import Path
from typing import Any

from claim_assistant.config.logging_config import get_logger
from claim_assistant.repositories.policies_repository import get_policy_by_number
from claim_assistant.schemas.tools import PolicyCoverageRequest

logger = get_logger(__name__)


def lookup_policy_coverage(
    policy_number: str,
    incident_date: str,
    damage_type: str,
    seed_dir: Path | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        req = PolicyCoverageRequest(
            policy_number=policy_number.strip(),
            incident_date=incident_date.strip(),
            damage_type=damage_type.strip().lower(),
        )
        incident_dt = date.fromisoformat(req.incident_date)
    except Exception:
        return {"ok": False, "error_code": "INVALID_INPUT", "message": "Invalid policy coverage request"}

    policy = get_policy_by_number(req.policy_number, seed_dir=seed_dir)
    if policy is None:
        return {"ok": False, "error_code": "POLICY_NOT_FOUND", "policy_number": req.policy_number}

    effective_dt = date.fromisoformat(policy.effective_date)
    expiry_dt = date.fromisoformat(policy.expiry_date)
    exclusions_checked = ["PERIOD-001", "CANCEL-001", "TP-OWN-001", "WEAR-001"]

    if incident_dt < effective_dt or incident_dt > expiry_dt:
        coverage_result = "not_covered"
        rule_ids = ["PERIOD-001"]
        explanation = "Incident date is outside the recorded policy period."
        active_on_date = False
    elif policy.cancelled_effective_date is not None and incident_dt >= date.fromisoformat(
        policy.cancelled_effective_date
    ):
        coverage_result = "not_covered"
        rule_ids = ["CANCEL-001"]
        explanation = "Policy was cancelled on or before the incident date."
        active_on_date = False
    elif policy.policy_type == "third_party_only":
        coverage_result = "not_covered"
        rule_ids = ["TP-OWN-001"]
        explanation = "Third-party-only policy excludes own-vehicle damage."
        active_on_date = True
    elif req.damage_type in ("wear_and_tear", "mechanical_breakdown", "engine_failure"):
        coverage_result = "not_covered"
        rule_ids = ["WEAR-001"]
        explanation = (
            "Wear and tear, mechanical breakdown, or standalone engine failure is excluded without an insured accident."
        )
        active_on_date = True
    elif policy.policy_type == "comprehensive" and policy.status == "active" and req.damage_type == "theft":
        coverage_result = "needs_review"
        rule_ids = ["THEFT-001"]
        explanation = "Active comprehensive policy theft claim; authority report and required evidence must be checked."
        active_on_date = True
    elif policy.policy_type == "comprehensive" and policy.status == "active" and req.damage_type == "fire_damage":
        coverage_result = "needs_review"
        rule_ids = ["FIRE-001"]
        explanation = (
            "Active comprehensive policy fire claim; cause and supporting authority evidence require investigation."
        )
        active_on_date = True
    elif policy.policy_type == "comprehensive" and policy.status == "active":
        coverage_result = "needs_review"
        rule_ids = ["OD-ACC-001"]
        explanation = "Active comprehensive policy; own-damage inspection and exclusions review required."
        active_on_date = True
    else:
        coverage_result = "needs_review"
        rule_ids = ["REVIEW-001"]
        explanation = "Policy requires manual coverage review."
        active_on_date = policy.status == "active"

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "tool=lookup_policy_coverage policy=%s result=%s duration_ms=%s",
        req.policy_number,
        coverage_result,
        duration_ms,
    )
    return {
        "ok": True,
        "policy_number": policy.policy_number,
        "policy_type": policy.policy_type,
        "document_id": policy.document_id,
        "active_on_date": active_on_date,
        "coverage_result": coverage_result,
        "rule_ids": rule_ids,
        "exclusions_checked": exclusions_checked,
        "deductible_inr": policy.deductible_inr,
        "explanation": explanation,
    }
