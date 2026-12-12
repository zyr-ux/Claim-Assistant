import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from knowledge_hub.api.routes import (
    audit_router,
    claims_router,
    documents_router,
    knowledge_router,
    reviews_router,
)
from knowledge_hub.config.database import get_chroma_collection, get_sqlite_connection
from knowledge_hub.config.logging_config import get_logger
from knowledge_hub.schemas.api import HealthResponse

logger = get_logger(__name__)


def create_app() -> FastAPI:
    application = FastAPI(title="KnowledgeHub API", version="0.1.0")

    @application.middleware("http")
    async def request_logging_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        correlation_id = request.headers.get("X-Correlation-Id", "").strip()
        if not correlation_id:
            correlation_id = str(uuid.uuid4())
        request.state.correlation_id = correlation_id

        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Correlation-Id"] = correlation_id
        logger.info(
            "method=%s path=%s status=%s duration_ms=%s correlation_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            correlation_id,
        )
        return response

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        correlation_id = getattr(request.state, "correlation_id", "")
        logger.error(
            "unhandled_error path=%s error=%s correlation_id=%s",
            request.url.path,
            type(exc).__name__,
            correlation_id,
        )
        return JSONResponse(
            status_code=500,
            content={"error_code": "INTERNAL_SERVER_ERROR", "message": "An unexpected error occurred."},
        )

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check() -> HealthResponse:
        sqlite_ready = False
        chroma_ready = False
        details: dict[str, str] = {}

        try:
            conn = get_sqlite_connection()
            try:
                conn.execute("SELECT 1").fetchone()
                sqlite_ready = True
            finally:
                conn.close()
        except Exception as exc:
            details["sqlite"] = type(exc).__name__

        try:
            collection = get_chroma_collection()
            collection.count()
            chroma_ready = True
        except Exception as exc:
            details["chroma"] = type(exc).__name__

        status = "degraded"
        if sqlite_ready and chroma_ready:
            status = "ok"

        return HealthResponse(
            status=status,
            sqlite_ready=sqlite_ready,
            chroma_ready=chroma_ready,
            details=details,
        )

    application.include_router(documents_router)
    application.include_router(knowledge_router)
    application.include_router(claims_router)
    application.include_router(reviews_router)
    application.include_router(audit_router)
    return application


app = create_app()
