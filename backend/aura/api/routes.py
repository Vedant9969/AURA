"""FastAPI route handlers exposing AURA health, chat, and user state endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from aura.agent.system import AURASystem
from aura.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    StateHistoryResponse,
    StateListResponse,
    StateRevokeResponse,
    TokenUsage,
)
from aura.config import settings
from aura.schemas import Scope, StateField

router = APIRouter()


def _validate_path_user_id(user_id: str) -> str:
    stripped = user_id.strip()
    if not stripped:
        raise ValueError("user_id must not be blank.")
    return stripped


def _get_or_create_system(request: Request, model_name: str) -> AURASystem:
    systems: dict[str, AURASystem] = request.app.state.aura_systems
    if model_name not in systems:
        systems[model_name] = AURASystem(
            state_manager=request.app.state.state_manager,
            conflict_resolver=request.app.state.conflict_resolver,
            ollama_client=request.app.state.ollama_client,
            model=model_name,
        )
    return systems[model_name]


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check PostgreSQL and Ollama readiness",
    responses={503: {"model": HealthResponse}},
)
def health_check(request: Request) -> HealthResponse | JSONResponse:
    db_ok = False
    try:
        db_ok = bool(request.app.state.database.check_connection())
    except Exception:
        db_ok = False

    ollama_ok = False
    try:
        ollama_ok = bool(request.app.state.ollama_health_check())
    except Exception:
        ollama_ok = False

    db_status = "ok" if db_ok else "unavailable"
    ollama_status = "ok" if ollama_ok else "unavailable"
    overall = "ok" if (db_ok and ollama_ok) else "degraded"

    payload = HealthResponse(
        status=overall,
        database=db_status,
        ollama=ollama_status,
        models={
            "dev_model": settings.dev_model,
            "main_model": settings.main_model,
        },
    )
    if overall != "ok":
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a user message through the AURA LangGraph pipeline",
)
def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    target_model = payload.model or settings.dev_model
    history = [{"role": turn.role.value, "content": turn.content} for turn in payload.history]

    with request.app.state.agent_lock:
        system = _get_or_create_system(request, target_model)
        result = system.answer(payload.user_id, payload.message, history=history)

    log = result.execution_log
    request_id = getattr(request.state, "request_id", "unknown")
    return ChatResponse(
        request_id=request_id,
        user_id=result.user_id,
        message=result.message,
        response=result.response,
        model_used=log.model_used or target_model,
        selected_tool=result.plan.selected_tool,
        tool_status=log.tool_status,
        plan=result.plan,
        retrieved_memory=result.retrieved_memory,
        tokens=TokenUsage(
            input_tokens=log.input_tokens,
            output_tokens=log.output_tokens,
            extraction_input_tokens=log.extraction_input_tokens,
            extraction_output_tokens=log.extraction_output_tokens,
            generation_input_tokens=log.generation_input_tokens,
            generation_output_tokens=log.generation_output_tokens,
        ),
        latency_seconds=log.latency_seconds,
    )


@router.get(
    "/state/{user_id}",
    response_model=StateListResponse,
    summary="Retrieve effective and stored state items for a user",
)
def get_user_state(
    request: Request,
    user_id: str,
    active_only: bool = True,
) -> StateListResponse:
    clean_user = _validate_path_user_id(user_id)
    effective = request.app.state.conflict_resolver.get_effective_state(clean_user)
    items = request.app.state.state_manager.get_state(clean_user, active_only=active_only)
    return StateListResponse(
        user_id=clean_user,
        effective_state={field.value: item for field, item in effective.items()},
        items=items,
    )


@router.get(
    "/state/{user_id}/history",
    response_model=StateHistoryResponse,
    summary="Retrieve chronological state mutation history for a user",
)
def get_user_state_history(request: Request, user_id: str) -> StateHistoryResponse:
    clean_user = _validate_path_user_id(user_id)
    history = request.app.state.state_manager.get_history(clean_user)
    return StateHistoryResponse(user_id=clean_user, history=history)


@router.delete(
    "/state/{user_id}/{field}",
    response_model=StateRevokeResponse,
    summary="Revoke active user state for a given field",
)
def revoke_user_state(
    request: Request,
    user_id: str,
    field: StateField,
    scope: Scope | None = None,
) -> StateRevokeResponse:
    clean_user = _validate_path_user_id(user_id)
    resolution = request.app.state.conflict_resolver.revoke_state(
        clean_user,
        field,
        scope=scope,
    )
    return StateRevokeResponse(user_id=clean_user, resolution=resolution)
