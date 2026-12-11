from typing import Any


def coordinate_assessment(
    claim: dict[str, Any],
    policy_findings: dict[str, Any],
    evidence_findings: dict[str, Any],
    estimate: dict[str, Any] | None,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    coverage_result = str(policy_findings.get("coverage_result", "needs_review"))
    missing_evidence = evidence_findings.get("evidence_missing", [])

    if coverage_result == "not_covered":
        recommendation = "needs_review"
    elif missing_evidence:
        recommendation = "needs_information"
    else:
        recommendation = "ready_for_human_review"

    total_estimate = None
    if estimate and estimate.get("ok"):
        total_estimate = estimate.get("total")

    summary_parts = [
        f"Claim {claim.get('claim_id')} ({claim.get('damage_type')}, {claim.get('severity')}).",
        str(policy_findings.get("finding", "")),
        str(evidence_findings.get("finding", "")),
    ]
    if total_estimate is not None:
        summary_parts.append(f"Indicative repair estimate: INR {total_estimate}.")

    return {
        "recommendation": recommendation,
        "summary": " ".join(summary_parts),
        "citations": citations or [],
    }
