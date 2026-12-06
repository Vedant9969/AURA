"""Targeted Stage A tests for C10 ablations, denominators, suite isolation, sequential, and stats."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from aura.agent import AuraAblationConfig, AURASystem
from aura.baselines import SystemId, create_baseline_system
from aura.config import settings
from aura.db import Database, StateRepository, resolve_database_url
from aura.llm.ollama_client import OllamaClient
from aura.schemas import (
    CheckType,
    ResponseCheck,
    Scope,
    SequentialScenario,
    SequentialTurn,
    Split,
    StateField,
    StateItem,
    StateSource,
    TestCase,
    TestCaseCategory,
    ToolName,
)
from aura.services import StateManager
from eval.analyze_results import analyze_case_rows, exact_mcnemar_pvalue, holm_bonferroni, wilson_ci
from eval.eval_baselines import evaluate_baselines, load_testcases
from eval.eval_baselines import main as eval_baselines_main
from eval.eval_sequential import evaluate_sequential

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sdk_resp(content: str, in_tok: int = 80, out_tok: int = 20) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=in_tok,
        eval_count=out_tok,
        model=settings.dev_model,
    )


def _mock_ollama(items: list[tuple[str, int, int]]) -> tuple[OllamaClient, Mock]:
    sdk = Mock()
    sdk.chat.side_effect = [_sdk_resp(txt, i, o) for txt, i, o in items]
    return OllamaClient(client=sdk), sdk


def _state_item(
    field: StateField,
    value: str,
    *,
    scope: Scope = Scope.long_term,
    source: StateSource = StateSource.explicit,
) -> StateItem:
    return StateItem(
        field=field,
        value=value,
        confidence=1.0,
        source=source,
        timestamp=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
        scope=scope,
        priority=1,
        active=True,
    )


@pytest.fixture(scope="module")
def c10_test_db() -> Database:
    db = Database(database_url=resolve_database_url(use_test_db=True))
    assert "test" in db.safe_url.rsplit("/", 1)[-1].lower()
    db.initialize()
    return db


def _cleanup_user(db: Database, user_id: str) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM state_items WHERE user_id = %s", (user_id,))


def test_a1_disables_prior_state_recall_while_preserving_db_persistence(c10_test_db: Database) -> None:
    uid = f"c10_a1_{uuid4().hex[:8]}"
    _cleanup_user(c10_test_db, uid)
    try:
        set_concise = json.dumps(
            {"operations": [{"field": "answer_length", "value": "concise", "scope": "long_term", "operation": "set"}]}
        )
        none_op = json.dumps(
            {"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]}
        )
        client, _ = _mock_ollama(
            [
                (set_concise, 50, 15),
                ("Saved concise.", 40, 5),
                (none_op, 50, 10),
                ("HTTP answer.", 40, 10),
            ]
        )
        sys_a1 = AURASystem(
            database=c10_test_db,
            ollama_client=client,
            ablation=AuraAblationConfig(use_prior_state=False),
        )

        # Turn 1: extracts and PERSISTS concise into aura_test
        r1 = sys_a1.answer(uid, "Keep answers concise.")
        assert len(r1.retrieved_memory) == 1
        assert r1.retrieved_memory[0].value == "concise"

        persisted = StateManager(StateRepository(c10_test_db)).get_state(uid, active_only=True)
        assert len(persisted) == 1 and persisted[0].value == "concise"

        # Turn 2: prior-state recall is disabled, so Turn 1's persisted state is NOT recalled
        r2 = sys_a1.answer(uid, "What is HTTP?")
        assert r2.retrieved_memory == []
    finally:
        _cleanup_user(c10_test_db, uid)


def test_a2_disables_conflict_resolution_cleanly(c10_test_db: Database) -> None:
    uid = f"c10_a2_{uuid4().hex[:8]}"
    _cleanup_user(c10_test_db, uid)
    try:
        set_concise = json.dumps(
            {"operations": [{"field": "answer_length", "value": "concise", "scope": "long_term", "operation": "set"}]}
        )
        client, _ = _mock_ollama([(set_concise, 50, 15), ("Reply.", 40, 10)])
        sys_a2 = create_baseline_system(
            SystemId.A2,
            database=c10_test_db,
            ollama_client=client,
        )
        res = sys_a2.answer(
            uid,
            "Switch to concise.",
            initial_state=[_state_item(StateField.answer_length, "detailed")],
        )
        # Conflict resolution disabled: oldest stale 'detailed' remains active alongside 'concise'
        all_active = StateManager(StateRepository(c10_test_db)).get_state(uid, active_only=True)
        assert len(all_active) == 2
        assert res.metadata["effective_state"] == [
            {"field": "answer_length", "value": "detailed", "scope": "long_term"}
        ]
    finally:
        _cleanup_user(c10_test_db, uid)


def test_a3_a4_a5_isolated_ablation_behaviors(c10_test_db: Database) -> None:
    # A3: skips extraction (only 1 Ollama call)
    uid_a3 = f"c10_a3_{uuid4().hex[:8]}"
    _cleanup_user(c10_test_db, uid_a3)
    try:
        client_a3, sdk_a3 = _mock_ollama([("Detailed reply.", 40, 10)])
        sys_a3 = create_baseline_system(SystemId.A3, database=c10_test_db, ollama_client=client_a3)
        res_a3 = sys_a3.answer(
            uid_a3,
            "Switch to concise.",
            initial_state=[_state_item(StateField.answer_length, "detailed")],
        )
        assert sdk_a3.chat.call_count == 1
        assert res_a3.metadata["extraction_input_tokens"] == 0
        assert res_a3.metadata["effective_state"][0]["value"] == "detailed"
    finally:
        _cleanup_user(c10_test_db, uid_a3)

    # A4: disables selective filtering (includes irrelevant current_goal on math query)
    uid_a4 = f"c10_a4_{uuid4().hex[:8]}"
    _cleanup_user(c10_test_db, uid_a4)
    try:
        none_op = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
        client_a4, _ = _mock_ollama([(none_op, 50, 10), ("20", 40, 5)])
        sys_a4 = create_baseline_system(SystemId.A4, database=c10_test_db, ollama_client=client_a4)
        res_a4 = sys_a4.answer(
            uid_a4,
            "What is 10 + 10?",
            initial_state=[
                _state_item(StateField.answer_length, "concise"),
                _state_item(StateField.current_goal, "Compilers"),
            ],
        )
        assert {r.field for r in res_a4.retrieved_memory} == {StateField.answer_length, StateField.current_goal}
    finally:
        _cleanup_user(c10_test_db, uid_a4)

    # A5: disables tools (forces direct_answer on calculator query)
    uid_a5 = f"c10_a5_{uuid4().hex[:8]}"
    _cleanup_user(c10_test_db, uid_a5)
    try:
        none_op = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
        client_a5, _ = _mock_ollama([(none_op, 50, 10), ("Probably 20.", 40, 5)])
        sys_a5 = create_baseline_system(SystemId.A5, database=c10_test_db, ollama_client=client_a5)
        res_a5 = sys_a5.answer(
            uid_a5,
            "What is 10 + 10?",
            initial_state=[_state_item(StateField.answer_length, "concise")],
        )
        assert res_a5.selected_tool == ToolName.direct_answer.value
        assert res_a5.metadata["tool_status"] == "skipped_direct_answer"
    finally:
        _cleanup_user(c10_test_db, uid_a5)


def test_suite_isolation_and_heldout_freeze_guard() -> None:
    pilot_dev = load_testcases(PROJECT_ROOT / "data" / "testcases", split="dev", suite="pilot")
    pilot_ho = load_testcases(PROJECT_ROOT / "data" / "testcases", split="heldout", suite="pilot")
    full_dev = load_testcases(PROJECT_ROOT / "data" / "testcases", split="dev", suite="full")
    full_ho = load_testcases(PROJECT_ROOT / "data" / "testcases", split="heldout", suite="full")

    assert len(pilot_dev) == 15
    assert len(pilot_ho) == 14
    assert len(full_dev) == 70
    assert len(full_ho) == 70

    # Refuses --suite full --split heldout without --confirm-heldout-frozen
    rc = eval_baselines_main(["--suite", "full", "--split", "heldout"])
    assert rc == 1


def test_metric_denominators_and_stateless_na_handling(c10_test_db: Database, tmp_path: Path) -> None:
    stateless_case = TestCase(
        id="tc_stateless_1",
        category=TestCaseCategory.tool_selection,
        split=Split.dev,
        history=[],
        query="What is 5 + 5?",
        initial_state=[],
        expected_state=[],
        expected_plan="Compute 10.",
        expected_tool=ToolName.calculator,
        checks=[ResponseCheck(type=CheckType.contains, value="10")],
    )
    none_op = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, _ = _mock_ollama(
        [
            ("ok", 5, 2),  # warmup
            ("10", 20, 3),  # S1
            (none_op, 50, 10),  # S5 ext
            ("10", 30, 3),  # S5 gen
        ]
    )
    case_rows: list[dict[str, object]] = []
    partial_csv = tmp_path / "partial.csv"
    summary = evaluate_baselines(
        cases=[stateless_case],
        models=[settings.dev_model],
        system_ids=[SystemId.S1, SystemId.S5],
        client=client,
        test_db=c10_test_db,
        warmup=True,
        suite="full",
        case_rows_out=case_rows,
        partial_cases_csv=partial_csv,
    )
    assert partial_csv.exists()
    by_sys = {r["system"]: r for r in summary}
    assert by_sys["S1"]["memory_retrieval_status"] == "structural_none"
    assert by_sys["S1"]["avg_memory_relevance_applicable"] == ""
    assert by_sys["S5"]["state_applicable_cases"] == 0
    assert by_sys["S5"]["final_state_accuracy"] == ""
    assert by_sys["S5"]["tool_execution_accuracy"] == 1.0


def test_sequential_runner_and_statistical_analysis(c10_test_db: Database, tmp_path: Path) -> None:
    scen = SequentialScenario(
        id="seq_unit_1",
        title="Set -> Revoke",
        category=TestCaseCategory.conflict_resolution,
        initial_state=[],
        turns=[
            SequentialTurn(
                turn_index=1,
                user_message="Keep answers concise.",
                expected_active_state=[_state_item(StateField.answer_length, "concise")],
                expected_tool=ToolName.direct_answer,
                checks=[ResponseCheck(type=CheckType.contains, value="concise")],
            ),
            SequentialTurn(
                turn_index=2,
                user_message="Cancel my concise rule.",
                expected_active_state=[],
                expected_removed_fields=[StateField.answer_length],
                expected_tool=ToolName.direct_answer,
                checks=[ResponseCheck(type=CheckType.contains, value="cleared")],
            ),
        ],
    )
    set_op = json.dumps(
        {"operations": [{"field": "answer_length", "value": "concise", "scope": "long_term", "operation": "set"}]}
    )
    rev_op = json.dumps(
        {"operations": [{"field": "answer_length", "value": None, "scope": None, "operation": "revoke"}]}
    )
    client, _ = _mock_ollama(
        [
            ("ok", 5, 2),
            (set_op, 50, 10),
            ("Set concise.", 40, 5),
            (rev_op, 50, 10),
            ("Rule cleared.", 40, 5),
        ]
    )
    partial_turns = tmp_path / "seq_turns.csv"
    sum_rows, scen_rows, turn_rows = evaluate_sequential(
        scenarios=[scen],
        models=[settings.dev_model],
        system_ids=[SystemId.S5],
        client=client,
        test_db=c10_test_db,
        warmup=True,
        partial_turns_csv=partial_turns,
    )
    assert partial_turns.exists()
    assert len(turn_rows) == 2
    assert sum_rows[0]["turn_state_accuracy"] == 1.0
    assert sum_rows[0]["revocation_accuracy"] == 1.0
    assert scen_rows[0]["final_turn_state_match"] == 1
    assert StateManager(StateRepository(c10_test_db)).get_state("eval_seq_S5_seq_unit_1", active_only=False) == []

    # Statistical analysis helpers
    assert exact_mcnemar_pvalue(10, 0) < 0.01
    assert holm_bonferroni([0.01, 0.04]) == [0.02, 0.04]
    lo, hi = wilson_ci(8, 10) or (0.0, 0.0)
    assert 0.4 < lo < hi < 1.0

    rows = [
        {"split": "dev", "model": "m1", "system": "S5", "case_id": f"c{i}", "checks_passed": "1", "checks_total": "1", "all_checks_passed": "True", "final_state_match": "1", "tool_match": "1", "memory_relevance_evaluated": "1.0", "input_tokens": "100", "output_tokens": "20", "e2e_latency_s": "1.0"}
        for i in range(12)
    ] + [
        {"split": "dev", "model": "m1", "system": "S1", "case_id": f"c{i}", "checks_passed": "0" if i < 10 else "1", "checks_total": "1", "all_checks_passed": "False" if i < 10 else "True", "final_state_match": "", "tool_match": "", "memory_relevance_evaluated": "", "input_tokens": "20", "output_tokens": "10", "e2e_latency_s": "0.5"}
        for i in range(12)
    ]
    analysis = analyze_case_rows(rows, n_boot=200)
    assert len(analysis["paired_comparisons"]) == 1
    assert analysis["paired_comparisons"][0]["s5_only_pass_b"] == 10
    assert analysis["paired_comparisons"][0]["statistically_significant"] is True


def test_combined_a1_a2_and_deactivated_rows(c10_test_db: Database) -> None:
    uid = f"c10_a1a2_{uuid4().hex[:8]}"
    _cleanup_user(c10_test_db, uid)
    try:
        mgr = StateManager(StateRepository(c10_test_db))
        old_item = mgr.add_state(uid, _state_item(StateField.answer_length, "detailed"))
        mgr.deactivate_state(old_item.id, user_id=uid)
        mgr.add_state(uid, _state_item(StateField.language, "Hindi"))

        none_op = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
        client, _ = _mock_ollama([(none_op, 50, 10), ("English reply.", 40, 5)])
        sys_combo = AURASystem(
            database=c10_test_db,
            ollama_client=client,
            ablation=AuraAblationConfig(use_prior_state=False, use_conflict_resolution=False),
        )
        res = sys_combo.answer(uid, "What is HTTP?")
        assert res.retrieved_memory == []
    finally:
        _cleanup_user(c10_test_db, uid)


def test_initial_state_alone_without_expected_state_is_na(c10_test_db: Database) -> None:
    case = TestCase(
        id="tc_init_only",
        category=TestCaseCategory.tool_selection,
        split=Split.dev,
        history=[],
        query="What is 5 + 5?",
        initial_state=[_state_item(StateField.answer_length, "concise")],
        expected_state=[],
        expected_plan="Compute 10.",
        expected_tool=ToolName.calculator,
        checks=[ResponseCheck(type=CheckType.contains, value="10")],
    )
    none_op = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    client, _ = _mock_ollama([("ok", 5, 2), (none_op, 50, 10), ("10", 30, 3)])
    case_rows: list[dict[str, object]] = []
    summary = evaluate_baselines(
        cases=[case],
        models=[settings.dev_model],
        system_ids=[SystemId.S5],
        client=client,
        test_db=c10_test_db,
        warmup=True,
        suite="full",
        case_rows_out=case_rows,
    )
    assert case_rows[0]["state_applicable"] is False
    assert case_rows[0]["final_state_match"] == ""
    assert summary[0]["state_applicable_cases"] == 0
    assert summary[0]["final_state_accuracy"] == ""
