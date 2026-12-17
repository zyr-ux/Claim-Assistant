from typing import Any

import streamlit as st


def record_correlation_id(payload: dict[str, Any]) -> None:
    corr_id = payload.get("correlation_id")
    if corr_id:
        st.session_state["last_correlation_id"] = str(corr_id)


def render_api_error(response: dict[str, Any], default_message: str = "Request failed") -> None:
    error_code = str(response.get("error_code", "ERROR"))
    message = str(response.get("message", default_message))
    st.error(f"{error_code}: {message}")
