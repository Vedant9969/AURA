"""Small, reproducible wrapper around the local Ollama chat API."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping, Sequence, TypeVar

import ollama
from pydantic import BaseModel, ValidationError

from aura.config import GENERATION_OPTIONS, settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class OllamaClientError(RuntimeError):
    """Raised when an Ollama request cannot be completed or parsed."""


@dataclass(frozen=True)
class ChatResult:
    """Raw chat content and metrics needed for fair experiment reporting."""

    content: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    tokens_per_second: float
    model: str


class OllamaClient:
    """Use configured models and shared generation options for every chat request."""

    def __init__(self, client: Any | None = None) -> None:
        self._client = client or ollama.Client(host=settings.ollama_host, timeout=60.0)
        self.last_response: ChatResult | None = None

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        model: str | None = None,
        schema: type[BaseModel] | None = None,
    ) -> ChatResult:
        """Send a chat request, optionally asking Ollama for a JSON-schema response."""
        selected_model = model or settings.dev_model
        request: dict[str, Any] = {
            "model": selected_model,
            "messages": list(messages),
            "options": GENERATION_OPTIONS,
        }
        if schema is not None:
            request["format"] = schema.model_json_schema()

        started_at = perf_counter()
        try:
            response = self._client.chat(**request)
        except Exception as exc:  # SDK exceptions vary between Ollama releases.
            raise self._request_error(selected_model, exc) from exc
        latency_seconds = perf_counter() - started_at

        content = self._response_value(self._response_value(response, "message", {}), "content", "")
        if not isinstance(content, str):
            raise OllamaClientError("Ollama returned a response without string message content.")

        output_tokens = self._integer_value(response, "eval_count")
        result = ChatResult(
            content=content,
            input_tokens=self._integer_value(response, "prompt_eval_count"),
            output_tokens=output_tokens,
            latency_seconds=latency_seconds,
            tokens_per_second=output_tokens / latency_seconds if latency_seconds else 0.0,
            model=str(self._response_value(response, "model", selected_model)),
        )
        self.last_response = result
        return result

    def chat_structured(
        self,
        messages: Sequence[Mapping[str, str]],
        schema: type[SchemaT],
        model: str | None = None,
    ) -> SchemaT:
        """Return a Pydantic-validated structured response from Ollama."""
        result = self.chat(messages=messages, model=model, schema=schema)
        try:
            return schema.model_validate_json(result.content)
        except ValidationError as exc:
            raise OllamaClientError(
                "Ollama returned content that does not match the requested schema: "
                f"{exc.errors(include_url=False)}"
            ) from exc

    @staticmethod
    def _response_value(response: Any, key: str, default: Any) -> Any:
        if isinstance(response, Mapping):
            return response.get(key, default)
        return getattr(response, key, default)

    @classmethod
    def _integer_value(cls, response: Any, key: str) -> int:
        value = cls._response_value(response, key, 0)
        return value if isinstance(value, int) else 0

    @staticmethod
    def _request_error(model: str, exc: Exception) -> OllamaClientError:
        message = str(exc).strip()
        if "not found" in message.lower() or "pull" in message.lower():
            detail = f"Model '{model}' is unavailable. Pull it with: ollama pull {model}."
        else:
            detail = (
                f"Could not reach Ollama at {settings.ollama_host}. "
                "Start it with 'ollama serve' and verify the service is running."
            )
        if message:
            detail = f"{detail} Original error: {message}"
        return OllamaClientError(detail)
