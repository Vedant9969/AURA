"""Request tracing middleware and sanitized exception handlers for AURA API."""

from __future__ import annotations

import logging
import re
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from aura.agent.pipeline import AuraPipelineError
from aura.api.schemas import ErrorResponse
from aura.db.database import DatabaseError, StateNotFoundError
from aura.llm.ollama_client import OllamaClientError
from aura.tools.executor import ToolExecutionError

logger = logging.getLogger("aura.api")
_VALID_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PG_CRED_RE = re.compile(r"(postgres(?:ql)?://[^:\s/]+:)[^@\s]+(@)", re.IGNORECASE)


def sanitize_error_text(text: str) -> str:
    """Redact any embedded PostgreSQL credentials from error strings."""
    return _PG_CRED_RE.sub(r"\1***\2", text)


def _get_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if isinstance(req_id, str) and req_id:
        return req_id
    return "unknown"


def _error_response(
    request: Request,
    *,
    status_code: int,
    detail: str,
    error_code: str,
) -> JSONResponse:
    payload = ErrorResponse(
        detail=sanitize_error_text(detail),
        error_code=error_code,
        request_id=_get_request_id(request),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def register_request_tracing(app: FastAPI) -> None:
    """Attach X-Request-ID generation and safe access logging middleware."""

    @app.middleware("http")
    async def request_tracing_middleware(request: Request, call_next):
        incoming = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming if _VALID_REQUEST_ID_RE.match(incoming) else uuid4().hex[:12]
        request.state.request_id = request_id

        started = perf_counter()
        response = await call_next(request)
        duration_ms = round((perf_counter() - started) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "api_request request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized exception handlers that never leak secrets or tracebacks."""

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        messages = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()) if part != "body")
            msg = str(err.get("msg", "Invalid value"))
            messages.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(messages) or "Request validation failed."
        return _error_response(
            request,
            status_code=422,
            detail=detail,
            error_code="validation_error",
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
        return _error_response(
            request,
            status_code=400,
            detail=str(exc) or "Invalid request.",
            error_code="invalid_request",
        )

    @app.exception_handler(StateNotFoundError)
    async def handle_state_not_found(request: Request, exc: StateNotFoundError) -> JSONResponse:
        return _error_response(
            request,
            status_code=404,
            detail=str(exc),
            error_code="state_not_found",
        )

    @app.exception_handler(DatabaseError)
    async def handle_database_error(request: Request, exc: DatabaseError) -> JSONResponse:
        logger.error("database_error request_id=%s err=%s", _get_request_id(request), sanitize_error_text(str(exc)))
        return _error_response(
            request,
            status_code=503,
            detail="Database service unavailable.",
            error_code="database_unavailable",
        )

    @app.exception_handler(OllamaClientError)
    async def handle_ollama_error(request: Request, exc: OllamaClientError) -> JSONResponse:
        logger.error("ollama_error request_id=%s err=%s", _get_request_id(request), sanitize_error_text(str(exc)))
        return _error_response(
            request,
            status_code=503,
            detail="LLM service unavailable. Verify Ollama is running and the model is pulled.",
            error_code="llm_unavailable",
        )

    @app.exception_handler(ToolExecutionError)
    async def handle_tool_error(request: Request, exc: ToolExecutionError) -> JSONResponse:
        return _error_response(
            request,
            status_code=400,
            detail=str(exc),
            error_code="unsupported_tool",
        )

    @app.exception_handler(AuraPipelineError)
    async def handle_pipeline_error(request: Request, exc: AuraPipelineError) -> JSONResponse:
        logger.error("pipeline_error request_id=%s err=%s", _get_request_id(request), sanitize_error_text(str(exc)))
        return _error_response(
            request,
            status_code=502,
            detail=str(exc) or "Agent pipeline failed.",
            error_code="pipeline_error",
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unexpected_api_error request_id=%s", _get_request_id(request))
        _ = exc
        return _error_response(
            request,
            status_code=500,
            detail="Internal server error.",
            error_code="internal_error",
        )
