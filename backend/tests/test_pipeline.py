"""Unit and integration tests for Module 6 (LangGraph core agent pipeline)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aura.agent import AURASystem, AuraPipelineError
from aura.cli import run_cli
from aura.config import settings
from aura.db import Database, DatabaseConnectionError, StateRepository, resolve_database_url
from aura.db.repository import HistoryAction
from aura.llm.ollama_client import OllamaClient, OllamaClientError
from aura.schemas import Scope, StateField, StateItem, StateSource, ToolName
from aura.services import ConflictResolver, StateManager
from aura.tools import DocumentRAGTool, ToolExecutionError, ToolExecutor, evaluate_expression


def _sdk_response(content: str, model: str = "qwen2.5:1.5b") -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=80,
        eval_count=20,
        model=model,
    )


def _mock_ollama(responses: list[str]) -> tuple[OllamaClient, Mock]:
    sdk_client = Mock()
    sdk_client.chat.side_effect = [_sdk_response(item) for item in responses]
    return OllamaClient(client=sdk_client), sdk_client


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


def test_1_simple_direct_answer_query(pg_test_db: Database) -> None:
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, _ = _mock_ollama([none_json, "Paris is the capital of France."])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    res = system.answer("u_direct", "What is the capital of France?")

    assert res.response == "Paris is the capital of France."
    assert res.plan.selected_tool == ToolName.direct_answer
    assert res.plan.requires_tool is False
    assert res.tool_result.success is True
    assert res.execution_log.tool_status == "skipped_direct_answer"
    assert res.retrieved_memory == []


def test_2_query_requiring_existing_memory_and_relevance_filtering(pg_test_db: Database) -> None:
    manager = StateManager(StateRepository(pg_test_db))
    ts = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)
    manager.add_state(
        "u_mem",
        StateItem(
            field=StateField.answer_length,
            value="concise",
            confidence=1.0,
            source=StateSource.explicit,
            timestamp=ts,
            scope=Scope.long_term,
            priority=1,
            active=True,
        ),
    )
    manager.add_state(
        "u_mem",
        StateItem(
            field=StateField.current_goal,
            value="Prepare for OS viva",
            confidence=1.0,
            source=StateSource.explicit,
            timestamp=ts,
            scope=Scope.long_term,
            priority=1,
            active=True,
        ),
    )

    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, sdk_client = _mock_ollama([none_json, "Binary search runs in O(log n) time."])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    res = system.answer("u_mem", "Explain how binary search works.")

    retrieved_fields = {ref.field for ref in res.retrieved_memory}
    assert StateField.answer_length in retrieved_fields
    assert StateField.current_goal not in retrieved_fields
    assert res.plan.requires_memory is True
    assert "answer_length=concise" in res.plan.response_style

    responder_prompt = sdk_client.chat.call_args_list[1].kwargs["messages"][1]["content"]
    assert "concise" in responder_prompt


def test_3_message_introducing_new_preference(pg_test_db: Database) -> None:
    ext_json = json.dumps(
        {
            "operations": [
                {
                    "field": "language",
                    "value": "Hindi",
                    "scope": "long_term",
                    "operation": "set",
                }
            ]
        }
    )
    client, _ = _mock_ollama([ext_json, "जरूर, अब से मैं हिंदी में उत्तर दूँगा।"])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    res = system.answer("u_new_pref", "Please reply in Hindi from now on.")

    assert any(ref.field == StateField.language and ref.value == "Hindi" for ref in res.retrieved_memory)
    assert "language:accept_new" in res.execution_log.conflict_decisions[0]

    effective = ConflictResolver(StateManager(StateRepository(pg_test_db))).get_effective_state("u_new_pref")
    assert effective[StateField.language].value == "Hindi"


def test_4_message_conflicting_with_existing_state(pg_test_db: Database) -> None:
    manager = StateManager(StateRepository(pg_test_db))
    manager.add_state(
        "u_conflict",
        StateItem(
            field=StateField.answer_length,
            value="concise",
            confidence=1.0,
            source=StateSource.explicit,
            timestamp=datetime(2026, 12, 6, 9, 0, 0, tzinfo=timezone.utc),
            scope=Scope.long_term,
            priority=1,
            active=True,
        ),
    )

    ext_json = json.dumps(
        {
            "operations": [
                {
                    "field": "answer_length",
                    "value": "detailed",
                    "scope": "long_term",
                    "operation": "set",
                }
            ]
        }
    )
    client, _ = _mock_ollama([ext_json, "Understood, I will provide detailed answers from now on."])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    res = system.answer("u_conflict", "Actually, keep answers detailed from now on.")

    assert "answer_length:update_existing" in res.execution_log.conflict_decisions[0]
    history = manager.get_history("u_conflict")
    assert [entry.action for entry in history] == [HistoryAction.created, HistoryAction.updated]
    assert history[1].previous_state is not None and history[1].previous_state.value == "concise"
    assert history[1].new_state is not None and history[1].new_state.value == "detailed"


def test_5_calculator_query(pg_test_db: Database) -> None:
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, sdk_client = _mock_ollama([none_json, "15% of 240 is 36."])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    res = system.answer("u_calc", "What is 15% of 240?")

    assert res.plan.selected_tool == ToolName.calculator
    assert res.tool_result.success is True
    assert res.tool_result.data["result"] == 36
    assert "36" in res.response
    responder_prompt = sdk_client.chat.call_args_list[1].kwargs["messages"][1]["content"]
    assert "36" in responder_prompt


def test_6_document_rag_query_populated_and_empty_graceful(pg_test_db: Database, tmp_path: Path) -> None:
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})

    # Empty data/docs directory handled gracefully
    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()
    empty_client, _ = _mock_ollama([none_json, "No matching documents were found in the local docs folder."])
    empty_sys = AURASystem(database=pg_test_db, ollama_client=empty_client, docs_dir=empty_dir)
    empty_res = empty_sys.answer("u_rag_empty", "What does the project document say about grading?")
    assert empty_res.plan.selected_tool == ToolName.document_rag
    assert empty_res.tool_result.success is True
    assert empty_res.tool_result.data["matches"] == []

    # Populated docs directory retrieves relevant chunk
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "aura_policy.md").write_text(
        "AURA Evaluation Policy\n\nAll experiments use temperature 0 and seed 42 for reproducibility.",
        encoding="utf-8",
    )
    pop_client, sdk_client = _mock_ollama([none_json, "AURA experiments use temperature 0 and seed 42."])
    pop_sys = AURASystem(database=pg_test_db, ollama_client=pop_client, docs_dir=docs_dir)
    pop_res = pop_sys.answer("u_rag", "According to the document, what seed and temperature does AURA use?")

    assert pop_res.plan.selected_tool == ToolName.document_rag
    assert pop_res.tool_result.success is True
    assert len(pop_res.tool_result.data["matches"]) == 1
    assert "seed 42" in pop_res.tool_result.output
    responder_prompt = sdk_client.chat.call_args_list[1].kwargs["messages"][1]["content"]
    assert "aura_policy.md" in responder_prompt


def test_7_temporary_override_once_cleans_up_after_response(pg_test_db: Database) -> None:
    manager = StateManager(StateRepository(pg_test_db))
    manager.add_state(
        "u_temp",
        StateItem(
            field=StateField.answer_length,
            value="concise",
            confidence=1.0,
            source=StateSource.explicit,
            timestamp=datetime(2026, 12, 6, 9, 0, 0, tzinfo=timezone.utc),
            scope=Scope.long_term,
            priority=1,
            active=True,
        ),
    )

    override_json = json.dumps(
        {
            "operations": [
                {
                    "field": "answer_length",
                    "value": "detailed",
                    "scope": "temporary",
                    "operation": "override_once",
                }
            ]
        }
    )
    client, sdk_client = _mock_ollama([override_json, "Here is a detailed explanation of recursion..."])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    res = system.answer("u_temp", "Explain recursion in detail this time.")

    # Temporary override was active during this turn's response generation:
    assert any(
        ref.field == StateField.answer_length
        and ref.value == "detailed"
        and ref.scope == Scope.temporary
        for ref in res.retrieved_memory
    )
    responder_prompt = sdk_client.chat.call_args_list[1].kwargs["messages"][1]["content"]
    assert '"value": "detailed"' in responder_prompt

    # After response generation, override_once item was deactivated and long_term concise is active again:
    effective_after = ConflictResolver(manager).get_effective_state("u_temp")
    assert effective_after[StateField.answer_length].value == "concise"
    assert effective_after[StateField.answer_length].scope == Scope.long_term

    temp_rows = manager.get_state("u_temp", active_only=False, scope=Scope.temporary)
    assert len(temp_rows) == 1
    assert temp_rows[0].active is False


def test_8_tool_execution_failure_captured_cleanly(pg_test_db: Database) -> None:
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, _ = _mock_ollama([none_json, "I cannot divide by zero."])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    res = system.answer("u_tool_fail", "Calculate 10 / 0")

    assert res.plan.selected_tool == ToolName.calculator
    assert res.tool_result.success is False
    assert "Division by zero" in (res.tool_result.error or "")
    assert res.execution_log.tool_status == "failed"
    assert len(res.execution_log.errors) == 1


def test_9_ollama_unavailable_preserves_existing_state(pg_test_db: Database) -> None:
    manager = StateManager(StateRepository(pg_test_db))
    manager.add_state(
        "u_ollama_down",
        StateItem(
            field=StateField.language,
            value="English",
            confidence=1.0,
            source=StateSource.explicit,
            timestamp=datetime(2026, 12, 6, 9, 0, 0, tzinfo=timezone.utc),
            scope=Scope.long_term,
            priority=1,
            active=True,
        ),
    )

    sdk_client = Mock()
    sdk_client.chat.side_effect = ConnectionError("connection refused")
    system = AURASystem(database=pg_test_db, ollama_client=OllamaClient(client=sdk_client))

    with pytest.raises(OllamaClientError, match="Could not reach Ollama"):
        system.answer("u_ollama_down", "Hello?")

    effective = ConflictResolver(manager).get_effective_state("u_ollama_down")
    assert effective[StateField.language].value == "English"


def test_10_postgresql_unavailable_raises_redacted_error() -> None:
    bad_db = Database("postgresql://postgres:secret_pw_xyz@127.0.0.1:59999/aura_test", connect_timeout=1)
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, _ = _mock_ollama([none_json])
    system = AURASystem(database=bad_db, ollama_client=client)

    with pytest.raises(DatabaseConnectionError) as exc_info:
        system.answer("u_db_down", "Hi")

    assert "secret_pw_xyz" not in str(exc_info.value)


def test_11_empty_invalid_input_and_unsupported_tool(pg_test_db: Database) -> None:
    client, _ = _mock_ollama([])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    with pytest.raises(ValueError, match="user_id"):
        system.answer("   ", "Hi")

    with pytest.raises(ValueError, match="message"):
        system.answer("u_valid", "   ")

    executor = ToolExecutor(DocumentRAGTool(documents={}))
    with pytest.raises(ToolExecutionError, match="Unsupported tool"):
        executor.execute("web_search", "latest news")

    with pytest.raises(ValueError):
        evaluate_expression("__import__('os').system('echo hi')")


def test_empty_llm_response_raises_pipeline_error(pg_test_db: Database) -> None:
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, _ = _mock_ollama([none_json, "   "])
    system = AURASystem(database=pg_test_db, ollama_client=client)

    with pytest.raises(AuraPipelineError, match="empty response"):
        system.answer("u_empty_resp", "Hello?")


def test_12_cli_multi_turn_and_exit(pg_test_db: Database) -> None:
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, _ = _mock_ollama(
        [
            none_json,
            "12 + 8 is 20.",
            none_json,
            "Recursion is when a function calls itself.",
        ]
    )
    system = AURASystem(database=pg_test_db, ollama_client=client)

    prompts = iter(["cli_user_1", "What is 12 + 8?", "Explain recursion.", "/exit"])
    outputs: list[str] = []
    rc = run_cli(
        system=system,
        input_fn=lambda _: next(prompts),
        output_fn=outputs.append,
    )

    assert rc == 0
    combined = "\n".join(outputs)
    assert "user_id=cli_user_1" in combined
    assert "12 + 8 is 20." in combined
    assert "[tool]    calculator (success)" in combined
    assert "Goodbye." in combined


@pytest.mark.integration
@pytest.mark.parametrize("model_name", [settings.dev_model, settings.main_model])
def test_end_to_end_real_ollama_and_postgres(pg_test_db: Database, model_name: str) -> None:
    system = AURASystem(database=pg_test_db, model=model_name)
    try:
        pref_turn = system.answer("u_e2e", "From now on, give me concise answers.")
        calc_turn = system.answer("u_e2e", "What is 25 * 4?")
    except OllamaClientError as exc:
        pytest.skip(f"Ollama integration unavailable: {exc}")

    assert pref_turn.response.strip()
    assert calc_turn.plan.selected_tool == ToolName.calculator
    assert calc_turn.tool_result.data.get("result") == 100
    assert "100" in calc_turn.response
    assert calc_turn.execution_log.model_used == model_name
    assert calc_turn.execution_log.latency_seconds > 0
