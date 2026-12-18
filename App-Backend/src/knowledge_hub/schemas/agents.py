from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["chat", "claim_assessment"] = Field(
        description="Target sub-agent for the user request."
    )
    claim_id: str | None = Field(
        default=None,
        description="Explicit motor claim ID if present, otherwise null.",
    )
