"""Unit and integration tests for StateExtractor and rule_extractor."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aura.config import GENERATION_OPTIONS
from aura.extractor import StateExtractor
from aura.llm.ollama_client import OllamaClient, OllamaClientError
from aura.rule_extractor import extract_with_rules
from aura.schemas import OperationType, Scope, StateField, StateItem, StateOperation


def _ollama_response(content: str, prompt_tokens: int = 100, eval_tokens: int = 25) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=prompt_tokens,
        eval_count=eval_tokens,
        model="qwen2.5:1.5b",
    )


def _sample_prior_state() -> list[StateItem]:
    return [
        StateItem(
            field=StateField.answer_length,
            value="detailed",
            confidence=1.0,
            source="explicit",
            timestamp="2026-12-06T00:00:00Z",
            scope=Scope.long_term,
            priority=1,
            active=True,
        )
    ]


def test_extractor_valid_output() -> None:
    sdk_client = Mock()
    raw = (
        '{"operations": [{"field": "answer_length", "value": "concise", '
        '"scope": "long_term", "operation": "set"}]}'
    )
    sdk_client.chat.return_value = _ollama_response(raw, prompt_tokens=120, eval_tokens=30)

    extractor = StateExtractor(client=OllamaClient(client=sdk_client))
    result = extractor.extract("Always keep replies concise.", prior_state=_sample_prior_state())

    assert result.used_fallback is False
    assert result.retries == 0
    assert result.input_tokens == 120
    assert result.output_tokens == 30
    assert result.latency_seconds >= 0
    assert result.raw_output == raw
    assert result.operations == [
        StateOperation(
            field=StateField.answer_length,
            value="concise",
            scope=Scope.long_term,
            operation=OperationType.set,
        )
    ]
    assert sdk_client.chat.call_args.kwargs["options"] == GENERATION_OPTIONS


def test_extractor_invalid_json_then_valid_retry() -> None:
    sdk_client = Mock()
    valid_raw = (
        '{"operations": [{"field": "language", "value": "Hindi", '
        '"scope": "temporary", "operation": "override_once"}]}'
    )
    sdk_client.chat.side_effect = [
        _ollama_response("{not valid json", prompt_tokens=110, eval_tokens=15),
        _ollama_response(valid_raw, prompt_tokens=140, eval_tokens=28),
    ]

    extractor = StateExtractor(client=OllamaClient(client=sdk_client))
    result = extractor.extract("Answer in Hindi this time.")

    assert result.used_fallback is False
    assert result.retries == 1
    assert result.input_tokens == 250
    assert result.output_tokens == 43
    assert result.raw_output == valid_raw
    assert len(result.operations) == 1
    assert result.operations[0].operation == OperationType.override_once

    retry_messages = sdk_client.chat.call_args_list[1].kwargs["messages"]
    assert "Previous output failed validation:" in retry_messages[1]["content"]


def test_extractor_two_failures_then_fallback() -> None:
    sdk_client = Mock()
    sdk_client.chat.side_effect = [
        _ollama_response("bad json 1", prompt_tokens=90, eval_tokens=10),
        _ollama_response("bad json 2", prompt_tokens=115, eval_tokens=12),
    ]

    extractor = StateExtractor(client=OllamaClient(client=sdk_client))
    result = extractor.extract("From now on, keep answers concise.")

    assert result.used_fallback is True
    assert result.retries == 1
    assert result.input_tokens == 205
    assert result.output_tokens == 22
    assert result.raw_output == "bad json 2"
    assert result.operations == [
        StateOperation(
            field=StateField.answer_length,
            value="concise",
            scope=Scope.long_term,
            operation=OperationType.set,
        )
    ]


def test_extractor_none_case_and_mixed_none_rejected() -> None:
    sdk_client = Mock()
    none_raw = '{"operations": [{"field": null, "value": null, "scope": null, "operation": "none"}]}'
    mixed_none_raw = (
        '{"operations": [{"field": null, "value": null, "scope": null, "operation": "none"}, '
        '{"field": "language", "value": "English", "scope": "long_term", "operation": "set"}]}'
    )
    sdk_client.chat.side_effect = [
        _ollama_response(mixed_none_raw, prompt_tokens=100, eval_tokens=20),
        _ollama_response(none_raw, prompt_tokens=130, eval_tokens=18),
    ]

    extractor = StateExtractor(client=OllamaClient(client=sdk_client))
    result = extractor.extract("What is the capital of France?")

    assert result.used_fallback is False
    assert result.retries == 1
    assert len(result.operations) == 1
    assert result.operations[0] == StateOperation(operation=OperationType.none)


def test_extractor_field_value_mismatch_rejected() -> None:
    sdk_client = Mock()
    mismatch_raw = (
        '{"operations": [{"field": "answer_length", "value": "Hindi", '
        '"scope": "long_term", "operation": "set"}]}'
    )
    sdk_client.chat.side_effect = [
        _ollama_response(mismatch_raw, prompt_tokens=100, eval_tokens=20),
        _ollama_response(mismatch_raw, prompt_tokens=120, eval_tokens=20),
    ]

    extractor = StateExtractor(client=OllamaClient(client=sdk_client))
    result = extractor.extract("What is 2 + 2?")

    assert result.used_fallback is True
    assert result.retries == 1
    assert result.operations == [StateOperation(operation=OperationType.none)]
    retry_prompt = sdk_client.chat.call_args_list[1].kwargs["messages"][1]["content"]
    assert "answer_length" in retry_prompt


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "From now on, give me concise answers.",
            [StateOperation(field=StateField.answer_length, value="concise", scope=Scope.long_term, operation=OperationType.set)],
        ),
        (
            "Always keep replies brief.",
            [StateOperation(field=StateField.answer_length, value="concise", scope=Scope.long_term, operation=OperationType.set)],
        ),
        (
            "Going forward, explain concepts in depth.",
            [StateOperation(field=StateField.answer_length, value="detailed", scope=Scope.long_term, operation=OperationType.set)],
        ),
        (
            "Explain recursion in detail this time.",
            [StateOperation(field=StateField.answer_length, value="detailed", scope=Scope.temporary, operation=OperationType.override_once)],
        ),
        (
            "Give me a short answer for this question.",
            [StateOperation(field=StateField.answer_length, value="concise", scope=Scope.temporary, operation=OperationType.override_once)],
        ),
        (
            "I'm a beginner in Python.",
            [StateOperation(field=StateField.knowledge_level, value="beginner", scope=Scope.long_term, operation=OperationType.set)],
        ),
        (
            "Use intermediate level explanations.",
            [StateOperation(field=StateField.knowledge_level, value="intermediate", scope=Scope.long_term, operation=OperationType.set)],
        ),
        (
            "Just once, make it advanced.",
            [StateOperation(field=StateField.knowledge_level, value="advanced", scope=Scope.temporary, operation=OperationType.override_once)],
        ),
        (
            "Please reply in Hindi for this one.",
            [StateOperation(field=StateField.language, value="Hindi", scope=Scope.temporary, operation=OperationType.override_once)],
        ),
        (
            "What is the time complexity of quicksort?",
            [StateOperation(operation=OperationType.none)],
        ),
    ],
)
def test_rule_extractor_samples(message: str, expected: list[StateOperation]) -> None:
    assert extract_with_rules(message) == expected


@pytest.mark.integration
def test_state_extractor_local_ollama_integration() -> None:
    extractor = StateExtractor()
    try:
        result = extractor.extract("From now on, give me concise answers.")
    except OllamaClientError as exc:
        pytest.skip(f"Ollama integration unavailable: {exc}")

    assert len(result.operations) >= 1
    assert all(isinstance(op, StateOperation) for op in result.operations)
