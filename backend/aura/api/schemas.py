"""FastAPI request and response Pydantic schemas for AURA."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from aura.agent.state import MemoryReference, PlanDecision
from aura.config import settings
from aura.db.repository import StateHistoryEntry, StoredStateItem
from aura.schemas import ToolName, TurnRole
from aura.services.conflict_resolver import ResolutionResult


class ChatTurnInput(BaseModel):
    """Single validated conversation turn passed in a chat request."""

    model_config = ConfigDict(extra="forbid")

    role: TurnRole
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Turn content must not be empty.")
        if len(stripped) > settings.max_message_chars:
            raise ValueError(
                f"Turn content exceeds max_message_chars ({settings.max_message_chars})."
            )
        return stripped


class ChatRequest(BaseModel):
    """Validated payload for POST /chat."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1)
    history: list[ChatTurnInput] = Field(default_factory=list)
    model: str | None = None

    @field_validator("user_id")
    @classmethod
    def _validate_user_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("user_id must not be blank.")
        return stripped

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank.")
        if len(stripped) > settings.max_message_chars:
            raise ValueError(
                f"message exceeds max_message_chars ({settings.max_message_chars})."
            )
        return stripped

    @field_validator("history")
    @classmethod
    def _validate_history_length(cls, value: list[ChatTurnInput]) -> list[ChatTurnInput]:
        if len(value) > settings.max_history_turns:
            raise ValueError(
                f"history exceeds max_history_turns ({settings.max_history_turns})."
            )
        return value

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        allowed = {settings.dev_model, settings.main_model}
        if value not in allowed:
            choices = ", ".join(sorted(allowed))
            raise ValueError(f"Unsupported model '{value}'. Allowed models: {choices}.")
        return value


class TokenUsage(BaseModel):
    """Token counts separating extraction and response generation."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    extraction_input_tokens: int = 0
    extraction_output_tokens: int = 0
    generation_input_tokens: int = 0
    generation_output_tokens: int = 0


class ChatResponse(BaseModel):
    """Structured response returned by POST /chat."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    user_id: str
    message: str
    response: str
    model_used: str
    selected_tool: ToolName
    tool_status: str
    plan: PlanDecision
    retrieved_memory: list[MemoryReference] = Field(default_factory=list)
    tokens: TokenUsage
    latency_seconds: float


class HealthResponse(BaseModel):
    """Dependency readiness response for GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    database: Literal["ok", "unavailable"]
    ollama: Literal["ok", "unavailable"]
    models: dict[str, str]


class StateListResponse(BaseModel):
    """Effective and stored user-state items for GET /state/{user_id}."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    effective_state: dict[str, StoredStateItem]
    items: list[StoredStateItem]


class StateHistoryResponse(BaseModel):
    """Chronological state mutation history for GET /state/{user_id}/history."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    history: list[StateHistoryEntry]


class StateRevokeResponse(BaseModel):
    """Revocation outcome returned by DELETE /state/{user_id}/{field}."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    resolution: ResolutionResult


class ErrorResponse(BaseModel):
    """Sanitized JSON error body without stack traces or credentials."""

    model_config = ConfigDict(extra="forbid")

    detail: str
    error_code: str
    request_id: str
