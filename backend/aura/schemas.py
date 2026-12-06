"""Core Pydantic data schemas for AURA state, extraction examples, and test cases."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AnswerLength(str, Enum):
    concise = "concise"
    detailed = "detailed"


class KnowledgeLevel(str, Enum):
    beginner = "beginner"
    intermediate = "intermediate"
    advanced = "advanced"


class ExampleStyle(str, Enum):
    practical = "practical"
    theoretical = "theoretical"
    code = "code"


class Language(str, Enum):
    English = "English"
    Hindi = "Hindi"


class Urgency(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class StateField(str, Enum):
    answer_length = "answer_length"
    knowledge_level = "knowledge_level"
    example_style = "example_style"
    language = "language"
    urgency = "urgency"
    current_goal = "current_goal"


class Scope(str, Enum):
    long_term = "long_term"
    temporary = "temporary"


class OperationType(str, Enum):
    set = "set"
    override_once = "override_once"
    revoke = "revoke"
    none = "none"


class StateSource(str, Enum):
    explicit = "explicit"
    inferred = "inferred"
    feedback = "feedback"


class ExtractionCategory(str, Enum):
    long_term = "long_term"
    temporary = "temporary"
    conflict = "conflict"
    goal_change = "goal_change"
    none = "none"
    noisy = "noisy"


class Split(str, Enum):
    dev = "dev"
    heldout = "heldout"


class TestCaseCategory(str, Enum):
    profile_recall = "profile_recall"
    latest_preference = "latest_preference"
    preference_evolution = "preference_evolution"
    conflict_resolution = "conflict_resolution"
    goal_change = "goal_change"
    tool_selection = "tool_selection"
    noisy_history = "noisy_history"


class TurnRole(str, Enum):
    system = "system"
    user = "user"
    assistant = "assistant"


class ToolName(str, Enum):
    calculator = "calculator"
    document_rag = "document_rag"
    direct_answer = "direct_answer"


class CheckType(str, Enum):
    max_words = "max_words"
    min_words = "min_words"
    language = "language"
    contains = "contains"
    not_contains = "not_contains"


_FIELD_VALUE_ENUMS: dict[StateField, type[Enum]] = {
    StateField.answer_length: AnswerLength,
    StateField.knowledge_level: KnowledgeLevel,
    StateField.example_style: ExampleStyle,
    StateField.language: Language,
    StateField.urgency: Urgency,
}


def _validate_field_value(field: StateField, value: str) -> None:
    """Validate fixed-enum state fields; current_goal allows any non-empty text."""
    if not value.strip():
        raise ValueError(f"{field.value} value must not be empty.")
    enum_cls = _FIELD_VALUE_ENUMS.get(field)
    if enum_cls is not None:
        valid = {member.value for member in enum_cls}
        if value not in valid:
            choices = ", ".join(sorted(valid))
            raise ValueError(f"Invalid value '{value}' for {field.value}; expected one of: {choices}.")


class StateOperation(BaseModel):
    """A state transition operation produced for a user message."""

    model_config = ConfigDict(extra="forbid")

    field: StateField | None = None
    value: str | None = None
    scope: Scope | None = None
    operation: OperationType

    @model_validator(mode="after")
    def validate_operation(self) -> "StateOperation":
        if self.operation == OperationType.none:
            if any(item is not None for item in (self.field, self.value, self.scope)):
                raise ValueError("Operation 'none' must have null field, value, and scope.")
            return self

        if self.field is None:
            raise ValueError(f"Operation '{self.operation.value}' requires 'field'.")

        if self.operation == OperationType.revoke:
            if self.value is not None:
                raise ValueError("Operation 'revoke' must not specify 'value'.")
            return self

        if self.value is None or self.scope is None:
            raise ValueError(f"Operation '{self.operation.value}' requires 'field', 'value', and 'scope'.")

        if self.operation == OperationType.override_once and self.scope != Scope.temporary:
            raise ValueError("Operation 'override_once' must use 'temporary' scope.")

        _validate_field_value(self.field, self.value)
        return self


class StateItem(BaseModel):
    """A single structured user-state entry."""

    model_config = ConfigDict(extra="forbid")

    field: StateField
    value: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    source: StateSource
    timestamp: datetime
    scope: Scope
    priority: int
    active: bool

    @model_validator(mode="after")
    def validate_value_for_field(self) -> "StateItem":
        _validate_field_value(self.field, self.value)
        return self


class ExtractionExample(BaseModel):
    """Gold extraction example pairing a message and prior state with expected operations."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: ExtractionCategory
    message: str = Field(min_length=1)
    prior_state: list[StateItem] = Field(default_factory=list)
    expected_operations: list[StateOperation] = Field(min_length=1)


class HistoryTurn(BaseModel):
    """One turn in a test case's prior conversation history."""

    model_config = ConfigDict(extra="forbid")

    role: TurnRole
    content: str = Field(min_length=1)
    timestamp: datetime


class ResponseCheck(BaseModel):
    """Rule-based check applied to an assistant response."""

    model_config = ConfigDict(extra="forbid")

    type: CheckType
    value: int | str

    @model_validator(mode="after")
    def validate_check_value(self) -> "ResponseCheck":
        if self.type in (CheckType.max_words, CheckType.min_words):
            if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value <= 0:
                raise ValueError(f"Check '{self.type.value}' requires a positive integer value.")
        else:
            if not isinstance(self.value, str) or not self.value.strip():
                raise ValueError(f"Check '{self.type.value}' requires a non-empty string value.")
            if self.type == CheckType.language:
                valid_langs = {lang.value for lang in Language}
                if self.value not in valid_langs:
                    choices = ", ".join(sorted(valid_langs))
                    raise ValueError(f"Check 'language' value must be one of: {choices}.")
        return self


class TestCase(BaseModel):
    """Frozen dataset test case format shared across S1-S5 evaluations."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: TestCaseCategory
    split: Split
    history: list[HistoryTurn] = Field(default_factory=list)
    query: str = Field(min_length=1)
    initial_state: list[StateItem] = Field(default_factory=list)
    expected_state: list[StateItem] = Field(default_factory=list)
    expected_plan: str = Field(min_length=1)
    expected_tool: ToolName
    checks: list[ResponseCheck] = Field(default_factory=list)


class SequentialTurn(BaseModel):
    """Single user turn inside a multi-turn sequential evaluation scenario."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=1)
    user_message: str = Field(min_length=1)
    expected_active_state: list[StateItem] = Field(default_factory=list)
    expected_removed_fields: list[StateField] = Field(default_factory=list)
    expected_tool: ToolName
    checks: list[ResponseCheck] = Field(default_factory=list)


class SequentialScenario(BaseModel):
    """Consecutive multi-turn evaluation scenario testing state accumulation and overrides."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    category: TestCaseCategory
    initial_state: list[StateItem] = Field(default_factory=list)
    turns: list[SequentialTurn] = Field(min_length=1)
