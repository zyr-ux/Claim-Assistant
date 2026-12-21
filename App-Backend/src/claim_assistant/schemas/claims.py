from pydantic import BaseModel, Field


class ClaimRecord(BaseModel):
    claim_id: str
    policy_number: str
    incident_date: str
    claim_status: str
    vehicle_type: str
    damage_type: str
    severity: str
    reported_description: str
    estimated_damage_amount: float
    assigned_team: str
    evidence_present: list[str] = Field(default_factory=list)
    evidence_missing: list[str] = Field(default_factory=list)


class PolicyRecord(BaseModel):
    policy_number: str
    policy_type: str
    document_id: str
    effective_date: str
    expiry_date: str
    cancelled_effective_date: str | None = None
    insured_declared_value: float
    deductible_inr: float
    status: str
