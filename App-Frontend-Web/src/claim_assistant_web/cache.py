from concurrent.futures import ThreadPoolExecutor
from typing import Any

import streamlit as st

from claim_assistant_web.api_client import (
    check_health,
    get_case_audit,
    get_claim,
    get_evaluation_scorecard,
    list_claims,
    list_reviews,
)


class _UncachedApiError(Exception):
    def __init__(self, response: dict[str, Any]) -> None:
        super().__init__(response.get("message", "API request failed"))
        self.response = response


@st.cache_data(ttl="30s", refresh_mode="background", show_spinner=False)
def cached_check_health() -> dict[str, Any]:
    return check_health()


@st.cache_data(ttl="5m", max_entries=20, show_spinner=False)
def _cached_list_claims_ok(role: str) -> dict[str, Any]:
    res = list_claims(role=role)
    if not res.get("ok"):
        raise _UncachedApiError(res)
    return res


@st.cache_data(ttl="5m", max_entries=100, show_spinner=False)
def _cached_get_claim_ok(claim_id: str, role: str) -> dict[str, Any]:
    res = get_claim(claim_id=claim_id, role=role)
    if not res.get("ok"):
        raise _UncachedApiError(res)
    return res


@st.cache_data(ttl="5m", max_entries=100, show_spinner=False)
def _cached_list_reviews_ok(role: str, status: str | None = None) -> dict[str, Any]:
    res = list_reviews(role=role, status=status)
    if not res.get("ok"):
        raise _UncachedApiError(res)
    return res


@st.cache_data(ttl="5m", max_entries=100, show_spinner=False)
def _cached_get_case_audit_ok(case_id: str, role: str) -> dict[str, Any]:
    res = get_case_audit(case_id=case_id, role=role)
    if not res.get("ok"):
        raise _UncachedApiError(res)
    return res


def cached_list_claims(role: str) -> dict[str, Any]:
    try:
        return _cached_list_claims_ok(role=role)
    except _UncachedApiError as exc:
        return exc.response


def cached_get_claim(claim_id: str, role: str) -> dict[str, Any]:
    try:
        return _cached_get_claim_ok(claim_id=claim_id, role=role)
    except _UncachedApiError as exc:
        return exc.response


def cached_list_reviews(role: str, status: str | None = None) -> dict[str, Any]:
    try:
        return _cached_list_reviews_ok(role=role, status=status)
    except _UncachedApiError as exc:
        return exc.response


def cached_get_case_audit(case_id: str, role: str) -> dict[str, Any]:
    try:
        return _cached_get_case_audit_ok(case_id=case_id, role=role)
    except _UncachedApiError as exc:
        return exc.response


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


@st.cache_resource
def get_chat_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=4)


@st.cache_data(ttl="5m", max_entries=20, show_spinner=False)
def _cached_get_evaluation_scorecard_ok(role: str) -> dict[str, Any]:
    res = get_evaluation_scorecard(role=role)
    if not res.get("ok"):
        raise _UncachedApiError(res)
    return res


def cached_get_evaluation_scorecard(role: str) -> dict[str, Any]:
    try:
        return _cached_get_evaluation_scorecard_ok(role=role)
    except _UncachedApiError as exc:
        return exc.response


def invalidate_evaluation_cache() -> None:
    _cached_get_evaluation_scorecard_ok.clear()


def invalidate_review_caches() -> None:
    _cached_list_reviews_ok.clear()
    _cached_get_case_audit_ok.clear()
    _cached_get_claim_ok.clear()
