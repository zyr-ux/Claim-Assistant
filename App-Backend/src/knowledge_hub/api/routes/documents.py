from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends

from knowledge_hub.api.dependencies import get_user_role
from knowledge_hub.schemas.api import IngestRequest
from knowledge_hub.services.knowledge_service import ingest_knowledge_corpus

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/ingest")
def ingest_documents_endpoint(
    body: Annotated[IngestRequest | None, Body()] = None,
    role: str = Depends(get_user_role),
) -> dict[str, Any]:
    del role
    document_id = None
    if body is not None:
        document_id = body.document_id
    return ingest_knowledge_corpus(document_id=document_id)
