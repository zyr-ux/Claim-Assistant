from typing import Any

import streamlit as st

from knowledge_hub_web.api_client import (
    check_health,
    get_case_audit,
    get_claim,
    list_claims,
    list_reviews,
)


@st.cache_data(ttl="5m", refresh_mode="background", show_spinner="Server: Checking...")
def cached_check_health() -> dict[str, Any]:
    return check_health()


@st.cache_data(ttl="5m", max_entries=20, show_spinner=False)
def cached_list_claims(role: str) -> dict[str, Any]:
    return list_claims(role=role)


@st.cache_data(ttl="5m", max_entries=100, show_spinner=False)
def cached_get_claim(claim_id: str, role: str) -> dict[str, Any]:
    return get_claim(claim_id=claim_id, role=role)


@st.cache_data(ttl="5m", max_entries=100, show_spinner=False)
def cached_list_reviews(role: str, status: str | None = None) -> dict[str, Any]:
    return list_reviews(role=role, status=status)


@st.cache_data(ttl="5m", max_entries=100, show_spinner=False)
def cached_get_case_audit(case_id: str, role: str) -> dict[str, Any]:
    return get_case_audit(case_id=case_id, role=role)


def get_claim_options(role: str) -> list[str]:
    claims_response = cached_list_claims(role=role)
    claim_options: list[str] = ["CLM-1004", "CLM-1001", "CLM-1007"]
    if claims_response.get("ok"):
        loaded_ids: list[str] = []
        for item in claims_response.get("claims", []):
            cid = str(item.get("claim_id", ""))
            if cid:
                loaded_ids.append(cid)
        if loaded_ids:
            claim_options = loaded_ids
    return claim_options


def invalidate_review_caches() -> None:
    cached_list_reviews.clear()
    cached_get_case_audit.clear()
    cached_get_claim.clear()
