import json
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from claim_assistant.api.dependencies import get_user_role, raise_for_service_error
from claim_assistant.schemas.api import PreliminaryAssessmentRequest, SubmitReviewBody
from claim_assistant.schemas.review import ReviewResponse
from claim_assistant.services.claim_service import (
    assess_claim,
    fetch_claim_details,
    list_all_claims,
    stream_claim_assessment,
)
from claim_assistant.services.review_service import submit_claim_for_review

router = APIRouter(prefix="/claims", tags=["claims"])


@router.get("", dependencies=[Depends(get_user_role)])
def list_claims_endpoint() -> dict[str, Any]:
    claims = list_all_claims()
    return {"claims": claims}


@router.get("/{claim_id}", dependencies=[Depends(get_user_role)])
def get_claim_endpoint(claim_id: str) -> dict[str, Any]:
    result = fetch_claim_details(claim_id=claim_id)
    raise_for_service_error(result)
    return result


def _ndjson_event_stream(claim_id: str, thread_id: str, role: str, max_steps: int) -> Iterator[str]:
    for event in stream_claim_assessment(
        claim_id=claim_id,
        thread_id=thread_id,
        role=role,
        max_steps=max_steps,
    ):
        yield json.dumps(event, default=str) + "\n"


@router.post("/{claim_id}/preliminary-assessment", response_model=None)
def preliminary_assessment_endpoint(
    claim_id: str,
    body: PreliminaryAssessmentRequest,
    role: str = Depends(get_user_role),
) -> dict[str, Any] | StreamingResponse:
    if body.stream:
        if not claim_id.strip() or not body.thread_id.strip():
            raise_for_service_error(
                {
                    "ok": False,
                    "error_code": "INVALID_INPUT",
                    "message": "claim_id and thread_id are required",
                }
            )
        claim = fetch_claim_details(claim_id=claim_id)
        raise_for_service_error(claim)
        return StreamingResponse(
            _ndjson_event_stream(
                claim_id=claim_id,
                thread_id=body.thread_id,
                role=role,
                max_steps=body.max_steps,
            ),
            media_type="application/x-ndjson",
        )

    result = assess_claim(
        claim_id=claim_id,
        thread_id=body.thread_id,
        role=role,
        max_steps=body.max_steps,
    )
    raise_for_service_error(result)
    return result


@router.post("/{claim_id}/submit-for-review", response_model=ReviewResponse)
def submit_for_review_endpoint(
    claim_id: str,
    body: SubmitReviewBody,
    role: str = Depends(get_user_role),
) -> dict[str, Any]:
    result = submit_claim_for_review(
        claim_id=claim_id,
        thread_id=body.thread_id,
        ai_recommendation=body.ai_recommendation,
        summary=body.summary,
        idempotency_key=body.idempotency_key,
        actor=role,
        assessment_id=body.assessment_id,
    )
    raise_for_service_error(result)
    return result
