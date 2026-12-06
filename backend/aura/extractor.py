"""Structured LLM state extractor with single retry and rule-based fallback."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from aura.config import settings
from aura.llm.ollama_client import OllamaClient, OllamaClientError
from aura.rule_extractor import extract_with_rules
from aura.schemas import OperationType, StateItem, StateOperation

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "extractor.txt"


class ExtractionPayload(BaseModel):
    """Structured output schema requested from Ollama."""

    model_config = ConfigDict(extra="forbid")

    operations: list[StateOperation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_none_exclusivity(self) -> "ExtractionPayload":
        has_none = any(op.operation == OperationType.none for op in self.operations)
        if has_none and len(self.operations) > 1:
            raise ValueError("A 'none' operation must be the only operation in operations.")
        return self


@dataclass(frozen=True)
class ExtractionResult:
    """Result and telemetry returned by StateExtractor.extract."""

    operations: list[StateOperation]
    used_fallback: bool
    retries: int
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    raw_output: str


def _is_retryable_output_error(exc: Exception) -> bool:
    """Return True for invalid JSON or schema validation failures, not transport errors."""
    if isinstance(exc, (ValidationError, ValueError, json.JSONDecodeError)):
        return True
    if isinstance(exc, OllamaClientError):
        msg = str(exc).lower()
        return (
            "does not match the requested schema" in msg
            or "without string message content" in msg
            or "invalid json" in msg
        )
    return False


class StateExtractor:
    """Extract StateOperation lists from a user message using Ollama structured output."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        model: str | None = None,
        prompt_path: Path | None = None,
    ) -> None:
        self._client = client or OllamaClient()
        self._model = model or settings.dev_model
        resolved_prompt = prompt_path or DEFAULT_PROMPT_PATH
        self._system_prompt = resolved_prompt.read_text(encoding="utf-8").strip()

    def extract(
        self,
        message: str,
        prior_state: Sequence[StateItem] | None = None,
    ) -> ExtractionResult:
        """Extract state operations, retrying once on validation failure before rule fallback."""
        prior_list = [
            {"field": item.field.value, "value": item.value, "scope": item.scope.value}
            for item in (prior_state or ())
            if item.active
        ]
        base_user_prompt = (
            f"prior_state: {json.dumps(prior_list, ensure_ascii=False)}\n"
            f"message: {json.dumps(message, ensure_ascii=False)}"
        )

        total_input_tokens = 0
        total_output_tokens = 0
        total_latency = 0.0
        raw_output = ""
        last_error: Exception | None = None

        for attempt in range(2):
            user_prompt = base_user_prompt
            if attempt == 1 and last_error is not None:
                user_prompt = (
                    f"{base_user_prompt}\n\n"
                    f"Previous output failed validation: {last_error}\n"
                    "Return valid JSON matching the schema."
                )

            messages = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            prev_response = getattr(self._client, "last_response", None)
            started_at = perf_counter()
            try:
                payload = self._client.chat_structured(
                    messages=messages,
                    schema=ExtractionPayload,
                    model=self._model,
                )
                elapsed = perf_counter() - started_at
                last_response = getattr(self._client, "last_response", None)
                if last_response is not None and last_response is not prev_response:
                    total_input_tokens += last_response.input_tokens
                    total_output_tokens += last_response.output_tokens
                    total_latency += last_response.latency_seconds
                    raw_output = last_response.content
                else:
                    total_latency += elapsed
                    raw_output = payload.model_dump_json()

                return ExtractionResult(
                    operations=payload.operations,
                    used_fallback=False,
                    retries=attempt,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    latency_seconds=total_latency,
                    raw_output=raw_output,
                )
            except Exception as exc:
                elapsed = perf_counter() - started_at
                last_response = getattr(self._client, "last_response", None)
                if last_response is not None and last_response is not prev_response:
                    total_input_tokens += last_response.input_tokens
                    total_output_tokens += last_response.output_tokens
                    total_latency += last_response.latency_seconds
                    raw_output = last_response.content
                else:
                    total_latency += elapsed

                if not _is_retryable_output_error(exc):
                    raise
                last_error = exc

        fallback_ops = extract_with_rules(message, prior_state)
        return ExtractionResult(
            operations=fallback_ops,
            used_fallback=True,
            retries=1,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            latency_seconds=total_latency,
            raw_output=raw_output,
        )
