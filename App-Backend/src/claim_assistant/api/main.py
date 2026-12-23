import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from claim_assistant.api.routes import (
    audit_router,
    claims_router,
    documents_router,
    evaluation_router,
    knowledge_router,
    reviews_router,
    threads_router,
)
from claim_assistant.config.database import get_chroma_collection, get_sqlite_connection
from claim_assistant.config.logging_config import get_logger
from claim_assistant.config.settings import GEMINI_API_KEY
from claim_assistant.schemas.api import HealthResponse
from claim_assistant.services.knowledge_service import ingest_knowledge_corpus

logger = get_logger(__name__)


@asynccontextmanager
async def _app_lifespan(application: FastAPI) -> AsyncIterator[None]:
    del application
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    try:
        collection = get_chroma_collection()
        if collection.count() == 0:
            logger.info("chroma_collection_empty running_startup_ingestion=true")
            result = ingest_knowledge_corpus()
            logger.info(
                "startup_ingestion_complete indexed_chunks=%s valid_documents=%s",
                result.get("indexed_chunks", 0),
                result.get("valid_documents", 0),
            )
    except Exception as exc:
        logger.error("startup_ingestion_failed error=%s", type(exc).__name__)
    yield


def create_app() -> FastAPI:
    application = FastAPI(title="Claim Assistant API", version="0.1.0", lifespan=_app_lifespan)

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

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        del request
        error_code = "HTTP_ERROR"
        message = str(exc.detail)
        if isinstance(exc.detail, dict):
            raw_code = exc.detail.get("error_code")
            if raw_code:
                error_code = str(raw_code)
            raw_message = exc.detail.get("message")
            if raw_message:
                message = str(raw_message)
        elif exc.status_code == 403:
            error_code = "FORBIDDEN"
        elif exc.status_code == 404:
            error_code = "NOT_FOUND"
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": error_code, "message": message},
            headers=exc.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "VALIDATION_ERROR",
                "message": "Request validation failed",
                "details": exc.errors(),
            },
        )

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
    application.include_router(evaluation_router)
    application.include_router(threads_router)
    return application


app = create_app()
