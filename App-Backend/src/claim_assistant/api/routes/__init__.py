from claim_assistant.api.routes.audit import router as audit_router
from claim_assistant.api.routes.claims import router as claims_router
from claim_assistant.api.routes.documents import router as documents_router
from claim_assistant.api.routes.evaluation import router as evaluation_router
from claim_assistant.api.routes.knowledge import router as knowledge_router
from claim_assistant.api.routes.reviews import router as reviews_router
from claim_assistant.api.routes.threads import router as threads_router

__all__ = [
    "audit_router",
    "claims_router",
    "documents_router",
    "evaluation_router",
    "knowledge_router",
    "reviews_router",
    "threads_router",
]
