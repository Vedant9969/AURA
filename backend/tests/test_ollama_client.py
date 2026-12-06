from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from aura.llm.ollama_client import OllamaClient, OllamaClientError


class Extraction(BaseModel):
    field: str
    value: str


def response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=12,
        eval_count=6,
        model="qwen2.5:1.5b",
    )


def test_chat_returns_content_metrics_and_shared_options() -> None:
    sdk_client = Mock()
    sdk_client.chat.return_value = response("hello")

    result = OllamaClient(client=sdk_client).chat([{"role": "user", "content": "Hi"}])

    assert result.content == "hello"
    assert result.input_tokens == 12
    assert result.output_tokens == 6
    assert result.model == "qwen2.5:1.5b"
    assert result.tokens_per_second >= 0
    assert sdk_client.chat.call_args.kwargs["options"] == {
        "temperature": 0,
        "seed": 42,
        "num_ctx": 4096,
        "num_predict": 384,
    }


def test_chat_structured_rejects_invalid_json() -> None:
    sdk_client = Mock()
    sdk_client.chat.return_value = response("not json")
    client = OllamaClient(client=sdk_client)

    with pytest.raises(OllamaClientError, match="does not match the requested schema"):
        client.chat_structured([{"role": "user", "content": "Hi"}], Extraction)


def test_chat_structured_rejects_schema_validation_failure() -> None:
    sdk_client = Mock()
    sdk_client.chat.return_value = response('{"field": "answer_length"}')
    client = OllamaClient(client=sdk_client)

    with pytest.raises(OllamaClientError, match="does not match the requested schema"):
        client.chat_structured([{"role": "user", "content": "Hi"}], Extraction)


def test_connection_error_has_actionable_message() -> None:
    sdk_client = Mock()
    sdk_client.chat.side_effect = ConnectionError("connection refused")
    client = OllamaClient(client=sdk_client)

    with pytest.raises(OllamaClientError, match="Could not reach Ollama"):
        client.chat([{"role": "user", "content": "Hi"}])


@pytest.mark.integration
def test_local_ollama_development_model() -> None:
    client = OllamaClient()
    try:
        result = client.chat(
            [{"role": "user", "content": "Reply with only the word ok."}],
        )
    except OllamaClientError as exc:
        pytest.skip(f"Ollama integration unavailable: {exc}")

    assert result.content
    assert result.model
