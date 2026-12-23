from fastapi import APIRouter, Depends

from claim_assistant.api.dependencies import get_user_role
from claim_assistant.models import AuditEvent
from claim_assistant.schemas.audit import AuditTimelineResponse
from claim_assistant.services.review_service import get_case_audit_timeline

router = APIRouter(prefix="/cases", tags=["audit"])


@router.get("/{case_id}/audit", response_model=AuditTimelineResponse, dependencies=[Depends(get_user_role)])
def get_case_audit_endpoint(case_id: str) -> dict[str, str | list[AuditEvent]]:
    return {"case_id": case_id, "events": get_case_audit_timeline(case_id=case_id)}
