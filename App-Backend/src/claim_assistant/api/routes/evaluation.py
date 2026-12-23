from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from claim_assistant.api.dependencies import get_user_role, raise_for_service_error
from claim_assistant.services.evaluation_service import get_latest_evaluation_scorecard, run_rag_evaluation

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.get("/scorecard", dependencies=[Depends(get_user_role)])
def get_evaluation_scorecard_endpoint() -> dict[str, Any]:
    return get_latest_evaluation_scorecard()


@router.post("/run", dependencies=[Depends(get_user_role)])
def run_evaluation_endpoint(top_k: Annotated[int, Query(gt=0)] = 5) -> dict[str, Any]:
    result = run_rag_evaluation(top_k=top_k)
    if not result.get("ok"):
        raise_for_service_error(result)
    return result
