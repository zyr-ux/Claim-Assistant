import time
from pathlib import Path
from typing import Any

from claim_assistant.config.logging_config import get_logger
from claim_assistant.repositories.claims_repository import get_claim_by_id
from claim_assistant.schemas.tools import ClaimLookupRequest

logger = get_logger(__name__)


def get_claim_details(claim_id: str, seed_dir: Path | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        req = ClaimLookupRequest(claim_id=claim_id.strip())
    except Exception:
        logger.info("tool=get_claim_details status=error error_code=INVALID_INPUT")
        return {"ok": False, "error_code": "INVALID_INPUT", "message": "claim_id must be non-empty"}

    claim = get_claim_by_id(req.claim_id, seed_dir=seed_dir)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    if claim is None:
        logger.info(
            "tool=get_claim_details claim_id=%s status=error error_code=CLAIM_NOT_FOUND duration_ms=%s",
            req.claim_id,
            duration_ms,
        )
        return {"ok": False, "error_code": "CLAIM_NOT_FOUND", "claim_id": req.claim_id}

    logger.info("tool=get_claim_details claim_id=%s status=ok duration_ms=%s", req.claim_id, duration_ms)
    result = claim.model_dump()
    result["ok"] = True
    return result
