from typing import Any

ROLE_ACCESS_LEVELS: dict[str, list[str]] = {
    "claims_officer": ["shared", "claims_officer", "officer"],
    "claims_reviewer": ["shared", "claims_officer", "claims_reviewer", "officer", "reviewer"],
}


def get_allowed_access_levels(role: str) -> list[str]:
    if role not in ROLE_ACCESS_LEVELS:
        return []
    return ROLE_ACCESS_LEVELS[role]


def build_chroma_where_filter(
    role: str,
    source_types: list[str] | None = None,
) -> dict[str, Any] | None:
    allowed = get_allowed_access_levels(role)
    if not allowed:
        return None

    conditions: list[dict[str, Any]] = [{"access_level": {"$in": allowed}}]
    if source_types:
        conditions.append({"source_type": {"$in": source_types}})

    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def filter_chunks_by_role_and_source(
    items: list[dict[str, Any]],
    role: str,
    source_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    allowed = get_allowed_access_levels(role)
    if not allowed:
        return []

    filtered: list[dict[str, Any]] = []
    for item in items:
        meta = item.get("metadata", {})
        access_level = str(meta.get("access_level", ""))
        if access_level not in allowed:
            continue
        if source_types:
            source_type = str(meta.get("source_type", ""))
            if source_type not in source_types:
                continue
        filtered.append(item)
    return filtered
