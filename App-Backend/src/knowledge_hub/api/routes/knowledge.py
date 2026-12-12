from typing import Any

from fastapi import APIRouter, Depends

from knowledge_hub.api.dependencies import get_session_id, get_user_role, raise_for_service_error
from knowledge_hub.schemas.api import KnowledgeQueryRequest
from knowledge_hub.services.knowledge_service import query_knowledge_base

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@router.post("/query")
def query_knowledge_endpoint(
    body: KnowledgeQueryRequest,
    role: str = Depends(get_user_role),
    header_session_id: str | None = Depends(get_session_id),
) -> dict[str, Any]:
    effective_session_id = body.session_id
    if not effective_session_id:
        effective_session_id = header_session_id

    result = query_knowledge_base(
        question=body.question,
        role=role,
        top_k=body.top_k,
        source_types=body.source_types,
        session_id=effective_session_id,
    )
    raise_for_service_error(result)
    return result
