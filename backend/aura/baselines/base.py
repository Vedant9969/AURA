"""Common models and interface shared by all S1-S5 evaluation configurations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from aura.agent.state import MemoryReference
from aura.schemas import StateItem, ToolName


class SystemId(str, Enum):
    S1 = "S1"
    S2 = "S2"
    S3 = "S3"
    S4 = "S4"
    S5 = "S5"
    A1 = "A1"
    A2 = "A2"
    A3 = "A3"
    A4 = "A4"
    A5 = "A5"


class BaselineResult(BaseModel):
    """Unified response and telemetry output across S1-S5."""

    model_config = ConfigDict(extra="forbid")

    system_id: SystemId
    user_id: str
    message: str
    response: str
    retrieved_memory: list[MemoryReference] = Field(default_factory=list)
    selected_tool: str = ToolName.direct_answer.value
    input_tokens: int = 0
    output_tokens: int = 0
    latency_seconds: float = 0.0
    model_used: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaselineSystem(Protocol):
    """Protocol implemented by every controlled configuration (S1-S5)."""

    system_id: SystemId

    @property
    def model(self) -> str: ...

    def answer(
        self,
        user_id: str,
        message: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
        initial_state: Sequence[StateItem] | None = None,
    ) -> BaselineResult: ...
