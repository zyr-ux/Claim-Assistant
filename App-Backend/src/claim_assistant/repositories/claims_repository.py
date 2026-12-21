import json
from pathlib import Path

from claim_assistant.config.settings import SEED_DATA_DIR
from claim_assistant.schemas.claims import ClaimRecord


def load_all_claims(seed_dir: Path | None = None) -> list[ClaimRecord]:
    base = seed_dir
    if base is None:
        base = SEED_DATA_DIR
    claims_path = base / "claims.json"
    with claims_path.open("r", encoding="utf-8") as file:
        raw_items = json.load(file)
    claims: list[ClaimRecord] = []
    for item in raw_items:
        claims.append(ClaimRecord(**item))
    return claims


def get_claim_by_id(claim_id: str, seed_dir: Path | None = None) -> ClaimRecord | None:
    claims = load_all_claims(seed_dir=seed_dir)
    for claim in claims:
        if claim.claim_id == claim_id:
            return claim
    return None
