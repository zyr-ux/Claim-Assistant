import uuid
from typing import Any

from fastapi import Depends, Header, HTTPException, Request

from knowledge_hub.retrieval.filters import ROLE_ACCESS_LEVELS

ERROR_STATUS_MAP = {
    "CLAIM_NOT_FOUND": 404,
    "REVIEW_NOT_FOUND": 404,
    "INVALID_INPUT": 400,
    "INVALID_DECISION": 422,
    "REASON_REQUIRED": 422,
}


def get_user_role(x_user_role: str = Header(default="claims_officer")) -> str:
    normalized = x_user_role.strip()
    if normalized not in ROLE_ACCESS_LEVELS:
        raise HTTPException(status_code=403, detail="Unauthorized role")
    return normalized


def require_reviewer_role(role: str = Depends(get_user_role)) -> str:
    if role != "claims_reviewer":
        raise HTTPException(status_code=403, detail="Reviewer role required")
    return role


def get_session_id(x_session_id: str | None = Header(default=None)) -> str | None:
    if x_session_id is None:
        return None
    cleaned = x_session_id.strip()
    if not cleaned:
        return None
    return cleaned


def get_correlation_id(request: Request) -> str:
    correlation_id = getattr(request.state, "correlation_id", None)
    if correlation_id:
        return str(correlation_id)
    return str(uuid.uuid4())


def raise_for_service_error(result: dict[str, Any]) -> None:
    if result.get("ok") is not False:
        return
    raw_code = result.get("error_code")
    if not raw_code:
        raw_code = result.get("error")
    if not raw_code:
        raw_code = "BAD_REQUEST"
    error_code = str(raw_code)
    status_code = ERROR_STATUS_MAP.get(error_code, 400)
    message = str(result.get("message", error_code))
    raise HTTPException(
        status_code=status_code,
        detail={"error_code": error_code, "message": message},
    )
