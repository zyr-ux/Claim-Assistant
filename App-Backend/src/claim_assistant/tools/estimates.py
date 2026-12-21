import json
import time
from pathlib import Path
from typing import Any

from claim_assistant.config.logging_config import get_logger
from claim_assistant.config.settings import SEED_DATA_DIR
from claim_assistant.schemas.tools import RepairEstimateRequest

logger = get_logger(__name__)


def _load_rate_card(seed_dir: Path | None = None) -> dict[str, Any]:
    base = seed_dir
    if base is None:
        base = SEED_DATA_DIR
    rate_path = base / "rate_card.json"
    with rate_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_repair_estimate(
    damage_type: str,
    vehicle_type: str,
    severity: str,
    seed_dir: Path | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        req = RepairEstimateRequest(
            damage_type=damage_type.strip().lower(),
            vehicle_type=vehicle_type.strip().lower(),
            severity=severity.strip().lower(),
        )
    except Exception:
        return {"ok": False, "error_code": "INVALID_INPUT", "message": "Invalid repair estimate request"}

    rate_card = _load_rate_card(seed_dir=seed_dir)
    damage_types = rate_card.get("damage_types", {})
    labour_rates = rate_card.get("labour_rate_per_hour", {})
    severity_multipliers = rate_card.get("severity_multiplier", {})
    tax_rate = float(rate_card.get("tax_rate", 0.18))

    matched_vehicle_key = None
    for key in labour_rates:
        if key.lower() == req.vehicle_type:
            matched_vehicle_key = key
            break

    if req.damage_type not in damage_types:
        return {"ok": False, "error_code": "UNKNOWN_DAMAGE_TYPE", "damage_type": req.damage_type}
    if matched_vehicle_key is None:
        return {"ok": False, "error_code": "UNKNOWN_VEHICLE_TYPE", "vehicle_type": req.vehicle_type}
    if req.severity not in severity_multipliers:
        return {"ok": False, "error_code": "UNKNOWN_SEVERITY", "severity": req.severity}

    damage_spec = damage_types[req.damage_type]
    labour_rate = float(labour_rates[matched_vehicle_key])
    s_mult = float(severity_multipliers[req.severity])

    line_items: list[dict[str, Any]] = []
    parts_subtotal = 0.0
    for part_name, base_cost in damage_spec.get("parts", {}).items():
        scaled_cost = round(float(base_cost) * s_mult, 2)
        parts_subtotal += scaled_cost
        line_items.append({"item": part_name, "category": "part", "amount": scaled_cost})

    labour_hours = float(damage_spec.get("labour_hours", 0))
    labour_cost = round(labour_hours * labour_rate * s_mult, 2)
    line_items.append({"item": "labour", "category": "labour", "amount": labour_cost})

    subtotal = round(parts_subtotal + labour_cost, 2)
    tax = round(subtotal * tax_rate, 2)
    total = round(subtotal + tax, 2)

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "tool=calculate_repair_estimate damage=%s total=%s duration_ms=%s",
        req.damage_type,
        total,
        duration_ms,
    )
    return {
        "ok": True,
        "currency": rate_card.get("currency", "INR"),
        "rate_card_id": rate_card.get("rate_card_id", "RC-2026-01"),
        "damage_type": req.damage_type,
        "vehicle_type": req.vehicle_type,
        "severity": req.severity,
        "line_items": line_items,
        "parts_subtotal": round(parts_subtotal, 2),
        "labour_cost": labour_cost,
        "tax": tax,
        "total": total,
        "assumptions": [
            f"Labour rate: {labour_rate}/hr",
            f"Severity multiplier: {s_mult}",
            f"Tax rate: {tax_rate}",
        ],
    }
