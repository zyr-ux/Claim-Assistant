import json
from pathlib import Path

from claim_assistant.config.settings import SEED_DATA_DIR
from claim_assistant.schemas.claims import PolicyRecord


def load_all_policies(seed_dir: Path | None = None) -> list[PolicyRecord]:
    base = seed_dir
    if base is None:
        base = SEED_DATA_DIR
    policies_path = base / "policies.json"
    with policies_path.open("r", encoding="utf-8") as file:
        raw_items = json.load(file)
    policies: list[PolicyRecord] = []
    for item in raw_items:
        policies.append(PolicyRecord(**item))
    return policies


def get_policy_by_number(policy_number: str, seed_dir: Path | None = None) -> PolicyRecord | None:
    policies = load_all_policies(seed_dir=seed_dir)
    for policy in policies:
        if policy.policy_number == policy_number:
            return policy
    return None
