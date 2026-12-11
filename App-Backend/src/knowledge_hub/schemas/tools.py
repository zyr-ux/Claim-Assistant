from pydantic import BaseModel, Field


class ClaimLookupRequest(BaseModel):
    claim_id: str = Field(..., min_length=1)


class PolicyCoverageRequest(BaseModel):
    policy_number: str = Field(..., min_length=1)
    incident_date: str = Field(..., min_length=10)
    damage_type: str = Field(..., min_length=1)


class RepairEstimateRequest(BaseModel):
    damage_type: str = Field(..., min_length=1)
    vehicle_type: str = Field(..., min_length=1)
    severity: str = Field(..., min_length=1)


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    role: str = "claims_officer"
    top_k: int = 5
    source_types: list[str] | None = None
