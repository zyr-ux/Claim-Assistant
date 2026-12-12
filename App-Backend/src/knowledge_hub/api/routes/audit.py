from typing import Any

from fastapi import APIRouter, Depends

from knowledge_hub.api.dependencies import get_user_role
from knowledge_hub.services.review_service import get_case_audit_timeline

router = APIRouter(prefix="/cases", tags=["audit"])


@router.get("/{case_id}/audit")
def get_case_audit_endpoint(case_id: str, role: str = Depends(get_user_role)) -> dict[str, Any]:
    del role
    events = get_case_audit_timeline(case_id=case_id)
    return {"case_id": case_id, "events": events}
