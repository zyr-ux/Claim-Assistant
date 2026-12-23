from typing import Any

from fastapi import APIRouter, Depends

from claim_assistant.api.dependencies import get_user_role, raise_for_service_error, require_reviewer_role
from claim_assistant.models import ReviewRequest
from claim_assistant.schemas.review import ReviewDecision, ReviewDecisionResponse, ReviewListResponse, ReviewResponse
from claim_assistant.services.review_service import get_review_details, list_review_requests, submit_review_decision

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.get("", response_model=ReviewListResponse, dependencies=[Depends(get_user_role)])
def list_reviews_endpoint(status: str | None = None) -> dict[str, list[ReviewRequest]]:
    return {"reviews": list_review_requests(status=status)}


@router.get("/{review_id}", response_model=ReviewResponse, dependencies=[Depends(get_user_role)])
def get_review_endpoint(review_id: str) -> dict[str, Any]:
    result = get_review_details(review_id=review_id)
    raise_for_service_error(result)
    return result


@router.post(
    "/{review_id}/decision",
    response_model=ReviewDecisionResponse,
    dependencies=[Depends(require_reviewer_role)],
)
def submit_review_decision_endpoint(
    review_id: str,
    body: ReviewDecision,
) -> dict[str, Any]:
    result = submit_review_decision(
        review_id=review_id,
        thread_id=None,
        decision=body.decision,
        reviewer_id=body.reviewer_id,
        reason=body.reason,
    )
    raise_for_service_error(result)
    return result
