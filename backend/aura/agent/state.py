"""Typed pipeline state and public response models for AURA Module 6."""

from __future__ import annotations

from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from aura.db.repository import StoredStateItem
from aura.schemas import Scope, StateField, StateOperation, StateSource, ToolName
from aura.services.conflict_resolver import ResolutionResult
from aura.tools.executor import ToolResult


class AuraAblationConfig(BaseModel):
    """Explicit feature switches for controlled A1-A5 ablation evaluations."""

    model_config = ConfigDict(extra="forbid")

    use_prior_state: bool = True
    use_conflict_resolution: bool = True
    use_extraction: bool = True
    use_selective_retrieval: bool = True
    use_tools: bool = True


class ConversationMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1)
    content: str = Field(min_length=1)


class MemoryReference(BaseModel):
    """Non-sensitive summary of a retrieved memory item used for planning and response."""

    model_config = ConfigDict(extra="forbid")

    id: int
    field: StateField
    value: str
    scope: Scope
    source: StateSource
    priority: int
    reason: str


class PlanDecision(BaseModel):
    """Deterministic planner output guiding tool selection and response generation."""

    model_config = ConfigDict(extra="forbid")

    user_intent: str
    requires_memory: bool
    requires_tool: bool
    selected_tool: ToolName
    response_style: str
    rationale: str


class ExecutionLog(BaseModel):
    """Structured per-turn audit record with no credentials or secrets."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    message: str
    extracted_operations: list[StateOperation] = Field(default_factory=list)
    conflict_decisions: list[str] = Field(default_factory=list)
    retrieved_memory: list[MemoryReference] = Field(default_factory=list)
    planner_decision: PlanDecision | None = None
    selected_tool: str = ToolName.direct_answer.value
    tool_status: str = "not_run"
    model_used: str = ""
    response: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    extraction_input_tokens: int = 0
    extraction_output_tokens: int = 0
    generation_input_tokens: int = 0
    generation_output_tokens: int = 0
    extraction_latency_seconds: float = 0.0
    generation_latency_seconds: float = 0.0
    latency_seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)


class AgentResponse(BaseModel):
    """Public return object from AURASystem.answer(user_id, message)."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    message: str
    response: str
    plan: PlanDecision
    tool_result: ToolResult
    retrieved_memory: list[MemoryReference] = Field(default_factory=list)
    execution_log: ExecutionLog


class AgentGraphState(TypedDict, total=False):
    """LangGraph state dictionary passed across all 9 pipeline nodes."""

    user_id: str
    message: str
    history: list[dict[str, str]]
    started_at: float
    extracted_operations: list[StateOperation]
    extraction_meta: dict[str, Any]
    resolution_results: list[ResolutionResult]
    ephemeral_override_ids: list[int]
    turn_state_ids: list[int]
    retrieved_items: list[StoredStateItem]
    retrieved_memory: list[MemoryReference]
    plan: PlanDecision
    selected_tool: ToolName
    tool_result: ToolResult
    response_text: str
    model_used: str
    generation_tokens: dict[str, int]
    generation_latency_seconds: float
    errors: list[str]
    execution_log: ExecutionLog
