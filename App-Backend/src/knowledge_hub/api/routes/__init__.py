from knowledge_hub.api.routes.audit import router as audit_router
from knowledge_hub.api.routes.claims import router as claims_router
from knowledge_hub.api.routes.documents import router as documents_router
from knowledge_hub.api.routes.knowledge import router as knowledge_router
from knowledge_hub.api.routes.reviews import router as reviews_router

__all__ = [
    "audit_router",
    "claims_router",
    "documents_router",
    "knowledge_router",
    "reviews_router",
]
