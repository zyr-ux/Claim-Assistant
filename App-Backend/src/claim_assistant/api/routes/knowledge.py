import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from claim_assistant.api.dependencies import get_session_id, get_user_role, raise_for_service_error
from claim_assistant.schemas.api import KnowledgeQueryRequest
from claim_assistant.services.knowledge_service import stream_knowledge_base

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


def _ndjson_knowledge_stream(
    question: str,
    role: str,
    top_k: int,
    source_types: list[str] | None,
    session_id: str | None,
) -> Iterator[str]:
    for event in stream_knowledge_base(
        question=question,
        role=role,
        top_k=top_k,
        source_types=source_types,
        session_id=session_id,
    ):
        yield json.dumps(event, default=str) + "\n"


@router.post("/query")
def query_knowledge_endpoint(
    body: KnowledgeQueryRequest,
    role: str = Depends(get_user_role),
    header_session_id: str | None = Depends(get_session_id),
) -> StreamingResponse:
    effective_session_id = body.session_id
    if not effective_session_id:
        effective_session_id = header_session_id

    if not body.question.strip():
        raise_for_service_error(
            {
                "ok": False,
                "error_code": "INVALID_INPUT",
                "message": "question must be non-empty",
            }
        )

    return StreamingResponse(
        _ndjson_knowledge_stream(
            question=body.question,
            role=role,
            top_k=body.top_k,
            source_types=body.source_types,
            session_id=effective_session_id,
        ),
        media_type="application/x-ndjson",
    )
