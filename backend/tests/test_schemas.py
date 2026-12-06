"""Unit tests for AURA Module 2 schemas and dataset validator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from aura.schemas import (
    CheckType,
    ExtractionCategory,
    ExtractionExample,
    HistoryTurn,
    OperationType,
    ResponseCheck,
    Scope,
    Split,
    StateField,
    StateItem,
    StateOperation,
    StateSource,
    TestCase as AuraTestCase,
    TestCaseCategory as AuraTestCaseCategory,
    ToolName,
    TurnRole,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from validate_data import main as validate_data_main  # noqa: E402
from validate_data import validate_data  # noqa: E402


def _make_state_item(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "field": "answer_length",
        "value": "concise",
        "confidence": 0.9,
        "source": "explicit",
        "timestamp": "2026-12-06T10:00:00Z",
        "scope": "long_term",
        "priority": 1,
        "active": True,
    }
    base.update(overrides)
    return base


def _make_test_case(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "tc_test_1",
        "category": "tool_selection",
        "split": "dev",
        "history": [
            {
                "role": "user",
                "content": "Keep explanations short.",
                "timestamp": "2026-12-06T10:00:00Z",
            }
        ],
        "query": "Compute 25 * 4.",
        "initial_state": [_make_state_item()],
        "expected_state": [_make_state_item()],
        "expected_plan": "Use calculator for arithmetic and return concise answer.",
        "expected_tool": "calculator",
        "checks": [
            {"type": "max_words", "value": 25},
            {"type": "contains", "value": "100"},
        ],
    }
    base.update(overrides)
    return base


def test_valid_models_and_free_text_goal() -> None:
    item = StateItem.model_validate(
        _make_state_item(field="current_goal", value="Prepare for OS viva", scope="temporary")
    )
    assert item.field == StateField.current_goal
    assert item.scope == Scope.temporary

    op_set = StateOperation(
        field=StateField.language,
        value="Hindi",
        scope=Scope.long_term,
        operation=OperationType.set,
    )
    op_override = StateOperation(
        field=StateField.answer_length,
        value="detailed",
        scope=Scope.temporary,
        operation=OperationType.override_once,
    )
    op_revoke = StateOperation(field=StateField.urgency, operation=OperationType.revoke)

    example = ExtractionExample(
        id="ext_valid",
        category=ExtractionCategory.conflict,
        message="Switch to Hindi and revoke urgency.",
        prior_state=[item],
        expected_operations=[op_set, op_override, op_revoke],
    )
    assert len(example.expected_operations) == 3

    tc = AuraTestCase.model_validate(_make_test_case())
    assert tc.split == Split.dev
    assert tc.expected_tool == ToolName.calculator
    assert tc.history[0].role == TurnRole.user
    assert tc.checks[0].type == CheckType.max_words


def test_none_operation_valid_and_invalid() -> None:
    op_none = StateOperation(operation=OperationType.none)
    assert op_none.field is None
    assert op_none.value is None
    assert op_none.scope is None

    example = ExtractionExample.model_validate(
        {
            "id": "ext_none",
            "category": "none",
            "message": "What is 2 + 2?",
            "prior_state": [],
            "expected_operations": [
                {"field": None, "value": None, "scope": None, "operation": "none"}
            ],
        }
    )
    assert example.expected_operations[0].operation == OperationType.none

    with pytest.raises(ValidationError):
        StateOperation(
            field=StateField.language,
            value=None,
            scope=None,
            operation=OperationType.none,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("answer_length", "concise"),
        ("answer_length", "detailed"),
        ("knowledge_level", "beginner"),
        ("knowledge_level", "intermediate"),
        ("knowledge_level", "advanced"),
        ("example_style", "practical"),
        ("example_style", "theoretical"),
        ("example_style", "code"),
        ("language", "English"),
        ("language", "Hindi"),
        ("urgency", "low"),
        ("urgency", "medium"),
        ("urgency", "high"),
        ("current_goal", "Revise B-tree indexing for tomorrow's viva"),
    ],
)
def test_valid_field_value_pairs(field: str, value: str) -> None:
    item = StateItem.model_validate(_make_state_item(field=field, value=value))
    assert item.field.value == field
    assert item.value == value

    op = StateOperation(
        field=StateField(field),
        value=value,
        scope=Scope.long_term,
        operation=OperationType.set,
    )
    assert op.field == StateField(field)
    assert op.value == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("answer_length", "Hindi"),
        ("answer_length", "medium"),
        ("knowledge_level", "high"),
        ("knowledge_level", "expert"),
        ("example_style", "beginner"),
        ("example_style", "visual"),
        ("language", "concise"),
        ("language", "French"),
        ("urgency", "code"),
        ("urgency", "critical"),
        ("current_goal", "   "),
    ],
)
def test_invalid_field_value_pairs(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        StateItem.model_validate(_make_state_item(field=field, value=value))

    with pytest.raises(ValidationError):
        StateOperation(
            field=StateField(field),
            value=value,
            scope=Scope.long_term,
            operation=OperationType.set,
        )


@pytest.mark.parametrize(
    "category",
    [
        "profile_recall",
        "latest_preference",
        "preference_evolution",
        "conflict_resolution",
        "goal_change",
        "tool_selection",
        "noisy_history",
    ],
)
def test_valid_testcase_categories(category: str) -> None:
    tc = AuraTestCase.model_validate(_make_test_case(category=category))
    assert tc.category == AuraTestCaseCategory(category)


def test_invalid_schema_enums() -> None:
    with pytest.raises(ValidationError):
        StateItem.model_validate(_make_state_item(scope="session"))

    with pytest.raises(ValidationError):
        StateItem.model_validate(_make_state_item(source="guessed"))

    with pytest.raises(ValidationError):
        StateOperation.model_validate(
            {"field": "language", "value": "English", "scope": "long_term", "operation": "delete"}
        )

    with pytest.raises(ValidationError):
        ExtractionExample.model_validate(
            {
                "id": "ext_bad_cat",
                "category": "unknown",
                "message": "hi",
                "prior_state": [],
                "expected_operations": [{"operation": "none"}],
            }
        )

    with pytest.raises(ValidationError):
        AuraTestCase.model_validate(_make_test_case(category="preference_adaptation"))

    with pytest.raises(ValidationError):
        AuraTestCase.model_validate(_make_test_case(split="train"))

    with pytest.raises(ValidationError):
        AuraTestCase.model_validate(_make_test_case(expected_tool="web_search"))

    with pytest.raises(ValidationError):
        ResponseCheck.model_validate({"type": "regex", "value": ".*"})

    with pytest.raises(ValidationError):
        HistoryTurn.model_validate(
            {"role": "tool", "content": "42", "timestamp": "2026-12-06T10:00:00Z"}
        )


def test_missing_fields_raise_validation_error() -> None:
    for required_key in ("field", "value", "confidence", "source", "timestamp", "scope", "priority", "active"):
        payload = _make_state_item()
        del payload[required_key]
        with pytest.raises(ValidationError):
            StateItem.model_validate(payload)

    with pytest.raises(ValidationError):
        StateOperation(field=StateField.language, value="English", operation=OperationType.set)

    with pytest.raises(ValidationError):
        StateOperation(operation=OperationType.revoke)

    with pytest.raises(ValidationError):
        ExtractionExample.model_validate(
            {"id": "ext_empty_ops", "category": "none", "message": "Hi", "expected_operations": []}
        )

    for required_key in ("id", "category", "split", "query", "expected_plan", "expected_tool"):
        tc_payload = _make_test_case()
        del tc_payload[required_key]
        with pytest.raises(ValidationError):
            AuraTestCase.model_validate(tc_payload)


def test_confidence_bounds() -> None:
    low_item = StateItem.model_validate(_make_state_item(confidence=0.0))
    high_item = StateItem.model_validate(_make_state_item(confidence=1.0))
    assert low_item.confidence == 0.0
    assert high_item.confidence == 1.0

    with pytest.raises(ValidationError):
        StateItem.model_validate(_make_state_item(confidence=-0.01))

    with pytest.raises(ValidationError):
        StateItem.model_validate(_make_state_item(confidence=1.01))


def test_duplicate_ids_fail_validation(tmp_path: Path) -> None:
    ext_dir = tmp_path / "extraction"
    tc_dir = tmp_path / "testcases"
    ext_dir.mkdir()
    tc_dir.mkdir()

    ex = {
        "id": "dup_1",
        "category": "none",
        "message": "Hello?",
        "prior_state": [],
        "expected_operations": [{"field": None, "value": None, "scope": None, "operation": "none"}],
    }
    (ext_dir / "examples.json").write_text(json.dumps([ex]), encoding="utf-8")
    (tc_dir / "case.json").write_text(json.dumps(_make_test_case(id="dup_1")), encoding="utf-8")

    _, errors = validate_data(tmp_path)
    assert len(errors) == 1
    assert "dup_1" in errors[0]
    assert "testcases/case.json" in errors[0]
    assert validate_data_main(tmp_path) == 1


def test_repo_data_files_validate_cleanly() -> None:
    counts, errors = validate_data(PROJECT_ROOT / "data")
    assert errors == []
    assert counts["ExtractionExample"] == {
        "long_term": 9,
        "temporary": 7,
        "conflict": 7,
        "goal_change": 4,
        "none": 5,
        "noisy": 4,
    }
    assert counts["TestCase"] == {
        "conflict_resolution": 24,
        "goal_change": 24,
        "latest_preference": 24,
        "noisy_history": 24,
        "preference_evolution": 24,
        "profile_recall": 24,
        "tool_selection": 25,
    }
    assert counts["SequentialScenario"] == {
        "conflict_resolution": 3,
        "goal_change": 2,
        "latest_preference": 1,
        "noisy_history": 1,
        "preference_evolution": 2,
        "profile_recall": 1,
        "tool_selection": 2,
    }
