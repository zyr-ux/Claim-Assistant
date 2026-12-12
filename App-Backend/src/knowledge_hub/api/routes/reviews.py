from typing import Any

from fastapi import APIRouter, Depends

from knowledge_hub.api.dependencies import get_user_role, raise_for_service_error, require_reviewer_role
from knowledge_hub.schemas.review import ReviewDecision
from knowledge_hub.services.review_service import get_review_details, submit_review_decision

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.get("/{review_id}")
def get_review_endpoint(review_id: str, role: str = Depends(get_user_role)) -> dict[str, Any]:
    del role
    result = get_review_details(review_id=review_id)
    raise_for_service_error(result)
    return result


@router.post("/{review_id}/decision")
def submit_review_decision_endpoint(
    review_id: str,
    body: ReviewDecision,
    role: str = Depends(require_reviewer_role),
) -> dict[str, Any]:
    del role
    existing = get_review_details(review_id=review_id)
    raise_for_service_error(existing)
    thread_id = str(existing["review"]["thread_id"])

    result = submit_review_decision(
        review_id=review_id,
        thread_id=thread_id,
        decision=body.decision,
        reviewer_id=body.reviewer_id,
        reason=body.reason,
    )
    raise_for_service_error(result)
    return result
