from typing import Any

from fastapi import APIRouter, Depends

from claim_assistant.api.dependencies import get_user_role
from claim_assistant.services.review_service import get_case_audit_timeline

router = APIRouter(prefix="/cases", tags=["audit"])


@router.get("/{case_id}/audit", dependencies=[Depends(get_user_role)])
def get_case_audit_endpoint(case_id: str) -> dict[str, Any]:
    events = get_case_audit_timeline(case_id=case_id)
    return {"case_id": case_id, "events": events}
