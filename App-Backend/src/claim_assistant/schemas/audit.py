from typing import Any

from pydantic import BaseModel, ConfigDict


class AuditEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    case_id: str
    event_type: str
    actor: str
    details: dict[str, Any]
    created_at: str


class AuditTimelineResponse(BaseModel):
    case_id: str
    events: list[AuditEventResponse]
