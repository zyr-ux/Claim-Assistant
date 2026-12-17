from datetime import datetime
from typing import Any, Literal

import streamlit as st

BadgeColor = Literal["red", "orange", "yellow", "blue", "green", "violet", "gray", "grey", "primary"]


def format_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "Unknown"
    return text.replace("_", " ").capitalize()


def format_timestamp(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return "Unknown"
    normalized = raw
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return raw
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def status_badge_style(status: str) -> tuple[BadgeColor, str]:
    normalized = status.strip().lower()
    if normalized in ("approve", "approved", "auto_approve", "covered", "open", "completed"):
        return ("green", ":material/check_circle:")
    if normalized in (
        "under_review",
        "needs_review",
        "manual_review",
        "pending",
        "partial",
        "request_more_information",
    ):
        return ("orange", ":material/schedule:")
    if normalized in ("deny", "denied", "reject", "rejected", "cancelled", "not_covered"):
        return ("red", ":material/cancel:")
    return ("blue", ":material/info:")


def record_correlation_id(payload: dict[str, Any]) -> None:
    corr_id = payload.get("correlation_id")
    if corr_id:
        st.session_state["last_correlation_id"] = str(corr_id)


def render_api_error(response: dict[str, Any], default_message: str = "Request failed") -> None:
    error_code = str(response.get("error_code", "ERROR"))
    message = str(response.get("message", default_message))
    st.error(f"{error_code}: {message}")


def render_role_restriction_warning(message: str) -> None:
    st.warning(message, icon=":material/lock:")
