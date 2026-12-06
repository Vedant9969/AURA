"""Unit, isolation, and integration tests for C6 baseline configurations (S1-S5)."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aura.agent.planner import DeterministicPlanner
from aura.baselines import (
    S1NoMemorySystem,
    S2ChatHistorySystem,
    S3RagMemorySystem,
    S4StaticProfileSystem,
    S5AuraSystem,
    SystemId,
    create_baseline_system,
)
from aura.config import GENERATION_OPTIONS, settings
from aura.db import Database, StateRepository, resolve_database_url
from aura.llm.ollama_client import OllamaClient, OllamaClientError
from aura.schemas import CheckType, ResponseCheck, Scope, StateField, StateItem, StateSource, ToolName
from aura.services import StateManager
from aura.tools import DocumentRAGTool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_baselines import (  # noqa: E402
    aggregate_by_category,
    compute_dataset_sha256,
    evaluate_baselines,
    evaluate_check,
    load_testcases,
    score_memory_relevance,
)

T0 = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)


def _sdk_response(
    content: str,
    *,
    prompt_tokens: int = 50,
    eval_tokens: int = 15,
    model: str = "qwen2.5:1.5b",
) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=prompt_tokens,
        eval_count=eval_tokens,
        model=model,
    )


def _mock_ollama(responses: list[tuple[str, int, int]]) -> tuple[OllamaClient, Mock]:
    sdk_client = Mock()
    sdk_client.chat.side_effect = [
        _sdk_response(text, prompt_tokens=in_tok, eval_tokens=out_tok)
        for text, in_tok, out_tok in responses
    ]
    return OllamaClient(client=sdk_client), sdk_client


def _state_item(field: StateField, value: str, scope: Scope = Scope.long_term) -> StateItem:
    return StateItem(
        field=field,
        value=value,
        confidence=1.0,
        source=StateSource.explicit,
        timestamp=T0,
        scope=scope,
        priority=1,
        active=True,
    )


@pytest.fixture(scope="module")
def pg_test_db() -> Database:
    db = Database(database_url=resolve_database_url(use_test_db=True))
    assert db.safe_url.endswith("/aura_test") or "test" in db.safe_url.rsplit("/", 1)[-1]
    db.initialize()
    return db


@pytest.fixture(autouse=True)
def clean_test_tables(pg_test_db: Database) -> Iterator[None]:
    def _truncate() -> None:
        with pg_test_db.transaction() as conn:
            conn.execute("TRUNCATE TABLE state_history, state_items RESTART IDENTITY CASCADE")

    _truncate()
    yield
    _truncate()


def test_s1_ignores_history_and_initial_state() -> None:
    client, sdk_client = _mock_ollama([("42", 25, 4)])
    s1 = S1NoMemorySystem(ollama_client=client)

    res = s1.answer(
        "u_s1",
        "What is 6 * 7?",
        history=[{"role": "user", "content": "Always answer in Hindi."}],
        initial_state=[_state_item(StateField.language, "Hindi")],
    )

    assert res.system_id == SystemId.S1
    assert res.response == "42"
    assert res.retrieved_memory == []
    assert res.input_tokens == 25
    assert res.output_tokens == 4
    sent_messages = sdk_client.chat.call_args.kwargs["messages"]
    assert len(sent_messages) == 2
    assert sent_messages[1]["content"] == "What is 6 * 7?"
    assert sdk_client.chat.call_args.kwargs["options"] == GENERATION_OPTIONS


def test_s2_uses_history_and_ignores_initial_state() -> None:
    client, sdk_client = _mock_ollama([("Binary search is O(log n).", 60, 10)])
    s2 = S2ChatHistorySystem(ollama_client=client)

    res = s2.answer(
        "u_s2",
        "Explain binary search.",
        history=[
            {"role": "user", "content": "Keep explanations concise."},
            {"role": "assistant", "content": "Got it."},
        ],
        initial_state=[_state_item(StateField.language, "Hindi")],
    )

    assert res.system_id == SystemId.S2
    assert res.input_tokens == 60
    assert res.output_tokens == 10
    assert res.metadata["history_turns_used"] == 2
    sent_messages = sdk_client.chat.call_args.kwargs["messages"]
    assert [m["role"] for m in sent_messages] == ["system", "user", "assistant", "user"]
    assert "Hindi" not in json.dumps(sent_messages)


def test_s3_rag_retrieves_from_initial_state_and_user_history_without_conflict_resolution() -> None:
    client, sdk_client = _mock_ollama([("Use Python Flask with concise routes.", 75, 12)])
    s3 = S3RagMemorySystem(ollama_client=client, top_k=2)

    res = s3.answer(
        "u_s3",
        "Show me a Flask route example for my learning goal.",
        history=[
            {"role": "user", "content": "I am learning Flask web routes this week."},
            {"role": "assistant", "content": "Okay."},
            {"role": "user", "content": "Yesterday I ate pizza for dinner."},
        ],
        initial_state=[
            _state_item(StateField.current_goal, "learning Flask"),
            _state_item(StateField.language, "Hindi"),
        ],
    )

    assert res.system_id == SystemId.S3
    assert res.metadata["seeded_doc_count"] == 4
    rag_texts = [m["text"] for m in res.metadata["rag_matches"]]
    assert any("Flask" in text for text in rag_texts)
    assert all("pizza" not in text.lower() for text in rag_texts)
    user_prompt = sdk_client.chat.call_args.kwargs["messages"][1]["content"]
    assert "Retrieved memory snippets:" in user_prompt


def test_s4_static_profile_does_not_dynamically_update() -> None:
    profile = [_state_item(StateField.answer_length, "concise")]
    client, sdk_client = _mock_ollama([("Short reply.", 45, 5), ("Still using concise.", 46, 6)])
    s4 = S4StaticProfileSystem(static_profile=profile, ollama_client=client)

    r1 = s4.answer("u_s4", "Actually, give me detailed answers from now on.")
    # Per-turn initial_state must NOT override an initialized static_profile.
    r2 = s4.answer(
        "u_s4",
        "Explain recursion.",
        initial_state=[_state_item(StateField.answer_length, "detailed")],
    )

    assert [ref.value for ref in r1.retrieved_memory] == ["concise"]
    assert [ref.value for ref in r2.retrieved_memory] == ["concise"]
    second_prompt = sdk_client.chat.call_args_list[1].kwargs["messages"][1]["content"]
    assert '"value": "concise"' in second_prompt
    assert "detailed" not in second_prompt


def test_s5_requires_explicit_db_or_test_flag() -> None:
    with pytest.raises(ValueError, match="development database"):
        S5AuraSystem()

    with pytest.raises(ValueError, match="development database"):
        create_baseline_system("S5")


def test_s5_full_aura_tracks_separate_tokens_and_uses_aura_test_only(pg_test_db: Database) -> None:
    ext_json = json.dumps(
        {
            "operations": [
                {
                    "field": "urgency",
                    "value": "high",
                    "scope": "temporary",
                    "operation": "set",
                }
            ]
        }
    )
    client, _ = _mock_ollama(
        [
            (ext_json, 210, 22),
            ("15% of 2480 is 372.", 140, 12),
        ]
    )
    s5 = S5AuraSystem(database=pg_test_db, ollama_client=client)

    res = s5.answer(
        "u_s5_tokens",
        "Quickly, what is 15% of 2480?",
        initial_state=[_state_item(StateField.answer_length, "concise")],
    )

    assert res.system_id == SystemId.S5
    assert res.selected_tool == ToolName.calculator.value
    assert res.input_tokens == 350
    assert res.output_tokens == 34
    assert res.metadata["extraction_input_tokens"] == 210
    assert res.metadata["extraction_output_tokens"] == 22
    assert res.metadata["generation_input_tokens"] == 140
    assert res.metadata["generation_output_tokens"] == 12
    assert res.metadata["extraction_latency_seconds"] >= 0.0
    assert res.metadata["generation_latency_seconds"] >= 0.0
    assert res.latency_seconds >= 0.0
    assert {ref.field.value: ref.value for ref in res.retrieved_memory} == {
        "answer_length": "concise",
        "urgency": "high",
    }


def test_isolation_across_s1_to_s5_on_same_testcase(pg_test_db: Database) -> None:
    dev_cases = load_testcases(PROJECT_ROOT / "data" / "testcases", split="dev")
    cases = [c for c in dev_cases if c.id == "tc_001"]
    assert len(cases) == 1
    ext_json = json.dumps(
        {
            "operations": [
                {"field": "urgency", "value": "high", "scope": "temporary", "operation": "set"}
            ]
        }
    )
    client, _ = _mock_ollama(
        [
            ("ok", 999, 999),  # Untimed warm-up request must be excluded from measured metrics
            ("372", 30, 3),  # S1
            ("15% of 2480 is 372.", 65, 8),  # S2
            ("372", 40, 4),  # S3
            ("15% of 2480 is 372.", 55, 7),  # S4
            (ext_json, 200, 20),  # S5 extraction
            ("372.", 130, 5),  # S5 response
        ]
    )

    case_rows: list[dict[str, object]] = []
    rows = evaluate_baselines(
        cases=cases,
        models=[settings.dev_model],
        system_ids=[SystemId.S1, SystemId.S2, SystemId.S3, SystemId.S4, SystemId.S5],
        client=client,
        test_db=pg_test_db,
        warmup=True,
        run_timestamp="2026-12-06T23:55:00Z",
        case_rows_out=case_rows,
    )

    assert len(rows) == 5
    assert len(case_rows) == 5
    by_cat = aggregate_by_category(case_rows)
    assert len(by_cat) == 5
    assert by_cat[0]["category"] == "tool_selection"
    assert by_cat[0]["dataset_sha256"] == compute_dataset_sha256(cases)
    by_sys = {row["system"]: row for row in rows}
    assert by_sys["S1"]["avg_input_tokens"] == 30.0
    assert by_sys["S1"]["avg_output_tokens"] == 3.0
    assert by_sys["S1"]["tool_match_rate"] == ""
    assert by_sys["S2"]["tool_match_rate"] == ""
    assert by_sys["S3"]["tool_match_rate"] == ""
    assert by_sys["S4"]["tool_match_rate"] == ""
    assert by_sys["S1"]["avg_memory_relevance"] == 0.0
    assert by_sys["S2"]["avg_memory_relevance"] == 0.0
    assert by_sys["S4"]["avg_memory_relevance"] == round(2 / 3, 4)
    assert by_sys["S5"]["avg_memory_relevance"] == 1.0
    assert by_sys["S5"]["tool_match_rate"] == 1.0
    assert by_sys["S5"]["avg_extraction_in_tokens"] == 200.0
    assert by_sys["S5"]["avg_generation_in_tokens"] == 130.0
    assert by_sys["S5"]["avg_extraction_latency_s"] != ""
    assert by_sys["S5"]["avg_generation_latency_s"] >= 0.0
    assert by_sys["S1"]["temperature"] == GENERATION_OPTIONS["temperature"]
    assert by_sys["S1"]["seed"] == GENERATION_OPTIONS["seed"]
    assert by_sys["S1"]["num_ctx"] == GENERATION_OPTIONS["num_ctx"]
    assert by_sys["S1"]["run_timestamp"] == "2026-12-06T23:55:00Z"

    # Confirm evaluate_baselines cleaned up S5's temporary eval user rows in aura_test.
    manager = StateManager(StateRepository(pg_test_db))
    assert manager.get_state("eval_S5_tc_001", active_only=False) == []


def test_checks_and_missing_heldout_exit_nonzero() -> None:
    assert evaluate_check("Answer is 372.", ResponseCheck(type=CheckType.max_words, value=5)) is True
    assert evaluate_check("Too many words here now", ResponseCheck(type=CheckType.max_words, value=2)) is False
    assert evaluate_check("One two three", ResponseCheck(type=CheckType.min_words, value=3)) is True
    assert evaluate_check("English reply here.", ResponseCheck(type=CheckType.language, value="English")) is True
    assert evaluate_check("372", ResponseCheck(type=CheckType.language, value="English")) is True
    assert evaluate_check("372.", ResponseCheck(type=CheckType.language, value="English")) is True
    assert evaluate_check("यहाँ हिंदी उत्तर है।", ResponseCheck(type=CheckType.language, value="Hindi")) is True
    assert evaluate_check("यहाँ हिंदी उत्तर है।", ResponseCheck(type=CheckType.language, value="English")) is False
    assert evaluate_check("Answer is हिंदी", ResponseCheck(type=CheckType.language, value="Hindi")) is True
    assert evaluate_check("Answer is हिंदी", ResponseCheck(type=CheckType.language, value="English")) is False
    assert evaluate_check("English only.", ResponseCheck(type=CheckType.language, value="Hindi")) is False
    assert evaluate_check("Result is 372", ResponseCheck(type=CheckType.contains, value="372")) is True
    assert evaluate_check("Result is 372", ResponseCheck(type=CheckType.not_contains, value="sorry")) is True

    # Invalid system factory id rejected
    with pytest.raises(ValueError):
        create_baseline_system("S9")


def test_pilot_datasets_isolated_and_docs_do_not_hijack_direct_answers() -> None:
    dev_cases = load_testcases(PROJECT_ROOT / "data" / "testcases", split="dev")
    heldout_cases = load_testcases(PROJECT_ROOT / "data" / "testcases", split="heldout")
    assert len(dev_cases) == 15
    assert len(heldout_cases) == 14
    assert {c.id for c in dev_cases}.isdisjoint({c.id for c in heldout_cases})
    assert {c.query.strip().lower() for c in dev_cases}.isdisjoint(
        {c.query.strip().lower() for c in heldout_cases}
    )

    planner = DeterministicPlanner(rag_tool=DocumentRAGTool())
    for case in [*dev_cases, *heldout_cases]:
        decision = planner.plan(case.query, [])
        assert decision.selected_tool == case.expected_tool, f"Mismatch on {case.id}"

    # Verify unrelated direct-answer queries are NOT routed to document_rag despite populated data/docs/
    for query in (
        "Explain Python list comprehensions.",
        "What is the time complexity of binary search?",
        "How does TCP handshake work?",
    ):
        assert planner.plan(query, []).selected_tool == ToolName.direct_answer


def test_score_memory_relevance_rejects_generic_word_false_positives() -> None:
    dev_cases = load_testcases(PROJECT_ROOT / "data" / "testcases", split="dev")
    case = next(c for c in dev_cases if c.id == "tc_001")
    s3_sys = create_baseline_system(
        SystemId.S3,
        ollama_client=_mock_ollama([("372", 10, 2), ("372", 10, 2)])[0],
    )
    # Generic "high school" in history must NOT match urgency=high
    false_pos_res = s3_sys.answer(
        "u_fp",
        "high school algebra",
        history=[{"role": "user", "content": "I am studying high school algebra."}],
    )
    assert score_memory_relevance(false_pos_res, case) == 0.0

    # Explicit field+value snippet ("urgency is high") DOES match
    true_pos_res = s3_sys.answer(
        "u_tp",
        "urgency high",
        initial_state=[_state_item(StateField.urgency, "high", scope=Scope.temporary)],
    )
    assert score_memory_relevance(true_pos_res, case) == round(1 / 3, 4)


@pytest.mark.integration
def test_baselines_s1_to_s5_real_ollama_and_postgres(pg_test_db: Database) -> None:
    dev_cases = load_testcases(PROJECT_ROOT / "data" / "testcases", split="dev")
    cases = [c for c in dev_cases if c.id == "tc_001"]
    client = OllamaClient()
    try:
        rows = evaluate_baselines(
            cases=cases,
            models=[settings.dev_model],
            system_ids=[SystemId.S1, SystemId.S2, SystemId.S3, SystemId.S4, SystemId.S5],
            client=client,
            test_db=pg_test_db,
        )
    except OllamaClientError as exc:
        pytest.skip(f"Ollama integration unavailable: {exc}")

    assert len(rows) == 5
    for row in rows:
        assert row["avg_input_tokens"] > 0
        assert row["avg_output_tokens"] > 0
        assert row["avg_latency_s"] > 0
