from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends

from claim_assistant.api.dependencies import get_user_role, raise_for_service_error
from claim_assistant.schemas.api import IngestRequest
from claim_assistant.services.knowledge_service import ingest_knowledge_corpus

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/ingest", dependencies=[Depends(get_user_role)])
def ingest_documents_endpoint(
    body: Annotated[IngestRequest | None, Body()] = None,
) -> dict[str, Any]:
    document_id = None
    if body is not None:
        document_id = body.document_id
        if document_id is not None and not document_id.strip():
            raise_for_service_error(
                {
                    "ok": False,
                    "error_code": "INVALID_INPUT",
                    "message": "document_id must be non-empty when provided",
                }
            )
    result = ingest_knowledge_corpus(document_id=document_id)
    raise_for_service_error(result)
    return result
