"""Sequential multi-turn evaluation runner for AURA C10."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aura.baselines import SystemId, create_baseline_system  # noqa: E402
from aura.config import GENERATION_OPTIONS, settings  # noqa: E402
from aura.db import Database  # noqa: E402
from aura.llm.ollama_client import OllamaClient, OllamaClientError  # noqa: E402
from aura.schemas import SequentialScenario  # noqa: E402
from eval.eval_baselines import (  # noqa: E402
    _cleanup_eval_user,
    _has_tool_routing,
    _is_stateful_system,
    _percentile,
    _write_csv,
    evaluate_check,
    get_git_commit,
    warmup_model,
)

SEQUENTIAL_PATH = PROJECT_ROOT / "data" / "testcases" / "sequential" / "sequential_suite.json"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def load_sequential_suite(path: Path = SEQUENTIAL_PATH) -> list[SequentialScenario]:
    if not path.exists():
        raise FileNotFoundError(f"Sequential suite not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Sequential suite JSON must be a list of scenarios.")
    return [SequentialScenario.model_validate(item) for item in raw]


def _turn_memory_relevance(
    retrieved_memory: list,
    expected_active: list,
    has_mem_retrieval: bool,
) -> float | str:
    if not has_mem_retrieval:
        return ""
    expected_pairs = [(item.field.value, item.value) for item in expected_active if item.active]
    if not expected_pairs:
        return ""
    retrieved_pairs = {(ref.field.value, ref.value) for ref in retrieved_memory}
    hits = sum(1 for pair in expected_pairs if pair in retrieved_pairs)
    return round(hits / len(expected_pairs), 4)


def evaluate_sequential(
    *,
    scenarios: list[SequentialScenario],
    models: list[str],
    system_ids: list[SystemId],
    client: OllamaClient,
    test_db: Database,
    warmup: bool = True,
    run_timestamp: str | None = None,
    git_commit: str | None = None,
    suite_sha256: str = "",
    partial_turns_csv: Path | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Execute sequential multi-turn scenarios and return (summary_rows, scenario_rows, turn_rows)."""
    timestamp_iso = run_timestamp or datetime.now(timezone.utc).isoformat()
    commit_sha = git_commit or get_git_commit()
    turn_rows: list[dict[str, object]] = []
    scenario_rows: list[dict[str, object]] = []

    partial_handle = None
    partial_writer = None
    try:
        for model_name in models:
            if warmup:
                warmup_model(client, model_name)

            for sys_id in system_ids:
                is_stateful = _is_stateful_system(sys_id)
                has_tools = _has_tool_routing(sys_id)
                has_mem_retrieval = sys_id not in {SystemId.S1, SystemId.S2}
                print(
                    f"Running sequential [{model_name}] {sys_id.value} ({len(scenarios)} scenarios)...",
                    flush=True,
                )

                for scen in scenarios:
                    eval_user_id = f"eval_seq_{sys_id.value}_{scen.id}"
                    if is_stateful:
                        _cleanup_eval_user(test_db, eval_user_id)

                    system = create_baseline_system(
                        sys_id,
                        database=test_db if is_stateful else None,
                        ollama_client=client,
                        model=model_name,
                        static_profile=scen.initial_state if sys_id == SystemId.S4 else None,
                    )

                    history: list[dict[str, str]] = []
                    scen_turn_rows: list[dict[str, object]] = []
                    try:
                        for turn in scen.turns:
                            res = system.answer(
                                eval_user_id,
                                turn.user_message,
                                history=history,
                                initial_state=scen.initial_state if turn.turn_index == 1 else None,
                            )
                            history.append({"role": "user", "content": turn.user_message})
                            history.append({"role": "assistant", "content": res.response})

                            check_results = [evaluate_check(res.response, chk) for chk in turn.checks]
                            passed_checks = sum(1 for ok in check_results if ok)
                            total_checks = len(check_results)
                            all_checks = all(check_results) if check_results else True

                            state_match: int | str = ""
                            revocation_ok: int | str = ""
                            if is_stateful:
                                actual_items = res.metadata.get("effective_state", [])
                                actual_set = {
                                    (str(x["field"]), str(x["value"]), str(x["scope"]))
                                    for x in actual_items
                                }
                                expected_set = {
                                    (s.field.value, s.value, s.scope.value)
                                    for s in turn.expected_active_state
                                    if s.active
                                }
                                active_fields = {str(x["field"]) for x in actual_items}
                                removed_absent = all(
                                    fld.value not in active_fields
                                    for fld in turn.expected_removed_fields
                                )
                                state_match = int(actual_set == expected_set and removed_absent)
                                if turn.expected_removed_fields:
                                    revocation_ok = int(removed_absent)

                            tool_match: int | str = (
                                int(res.selected_tool == turn.expected_tool.value) if has_tools else ""
                            )
                            tool_exec_ok: int | str = (
                                int(
                                    res.selected_tool == turn.expected_tool.value
                                    and res.metadata.get("tool_status") == "success"
                                )
                                if (has_tools and turn.expected_tool.value != "direct_answer")
                                else ""
                            )
                            mem_rel = _turn_memory_relevance(
                                res.retrieved_memory,
                                turn.expected_active_state,
                                has_mem_retrieval,
                            )

                            t_row: dict[str, object] = {
                                "run_timestamp": timestamp_iso,
                                "git_commit": commit_sha,
                                "suite_sha256": suite_sha256,
                                "scenario_id": scen.id,
                                "category": scen.category.value,
                                "turn_index": turn.turn_index,
                                "model": model_name,
                                "system": sys_id.value,
                                "temperature": GENERATION_OPTIONS["temperature"],
                                "seed": GENERATION_OPTIONS["seed"],
                                "checks_passed": passed_checks,
                                "checks_total": total_checks,
                                "all_checks_passed": all_checks,
                                "turn_state_match": state_match,
                                "revocation_ok": revocation_ok,
                                "memory_relevance": mem_rel,
                                "expected_tool": turn.expected_tool.value,
                                "selected_tool": res.selected_tool,
                                "tool_match": tool_match,
                                "tool_execution_ok": tool_exec_ok,
                                "input_tokens": res.input_tokens,
                                "output_tokens": res.output_tokens,
                                "e2e_latency_s": round(res.latency_seconds, 4),
                            }
                            scen_turn_rows.append(t_row)
                            turn_rows.append(t_row)

                            if partial_turns_csv is not None:
                                if partial_writer is None:
                                    partial_turns_csv.parent.mkdir(parents=True, exist_ok=True)
                                    partial_handle = partial_turns_csv.open("w", newline="", encoding="utf-8")
                                    partial_writer = csv.DictWriter(partial_handle, fieldnames=list(t_row.keys()))
                                    partial_writer.writeheader()
                                partial_writer.writerow(t_row)
                                partial_handle.flush()
                    finally:
                        if is_stateful:
                            _cleanup_eval_user(test_db, eval_user_id)

                    state_vals = [int(r["turn_state_match"]) for r in scen_turn_rows if r["turn_state_match"] != ""]
                    scenario_rows.append(
                        {
                            "run_timestamp": timestamp_iso,
                            "git_commit": commit_sha,
                            "suite_sha256": suite_sha256,
                            "scenario_id": scen.id,
                            "category": scen.category.value,
                            "model": model_name,
                            "system": sys_id.value,
                            "turns": len(scen_turn_rows),
                            "checks_passed": sum(int(r["checks_passed"]) for r in scen_turn_rows),
                            "checks_total": sum(int(r["checks_total"]) for r in scen_turn_rows),
                            "all_turns_checks_passed": all(bool(r["all_checks_passed"]) for r in scen_turn_rows),
                            "all_turns_state_match": int(all(v == 1 for v in state_vals)) if state_vals else "",
                            "final_turn_state_match": state_vals[-1] if state_vals else "",
                            "total_input_tokens": sum(int(r["input_tokens"]) for r in scen_turn_rows),
                            "total_output_tokens": sum(int(r["output_tokens"]) for r in scen_turn_rows),
                            "avg_turn_latency_s": round(
                                sum(float(r["e2e_latency_s"]) for r in scen_turn_rows) / len(scen_turn_rows),
                                3,
                            ),
                        }
                    )
    finally:
        if partial_handle is not None:
            partial_handle.close()

    summary_rows: list[dict[str, object]] = []
    for model_name in models:
        for sys_id in system_ids:
            m_turns = [r for r in turn_rows if r["model"] == model_name and r["system"] == sys_id.value]
            if not m_turns:
                continue
            m_scens = [r for r in scenario_rows if r["model"] == model_name and r["system"] == sys_id.value]
            chk_p = sum(int(r["checks_passed"]) for r in m_turns)
            chk_t = sum(int(r["checks_total"]) for r in m_turns)
            state_vals = [int(r["turn_state_match"]) for r in m_turns if r["turn_state_match"] != ""]
            final_vals = [int(r["final_turn_state_match"]) for r in m_scens if r["final_turn_state_match"] != ""]
            rev_vals = [int(r["revocation_ok"]) for r in m_turns if r["revocation_ok"] != ""]
            tool_vals = [int(r["tool_match"]) for r in m_turns if r["tool_match"] != ""]
            tool_exec_vals = [int(r["tool_execution_ok"]) for r in m_turns if r["tool_execution_ok"] != ""]
            lats = sorted(float(r["e2e_latency_s"]) for r in m_turns)

            summary_rows.append(
                {
                    "run_timestamp": timestamp_iso,
                    "git_commit": commit_sha,
                    "suite_sha256": suite_sha256,
                    "model": model_name,
                    "system": sys_id.value,
                    "scenarios": len(m_scens),
                    "turns": len(m_turns),
                    "check_pass_rate": round(chk_p / chk_t, 4) if chk_t else 0.0,
                    "turn_state_applicable": len(state_vals),
                    "turn_state_accuracy": round(sum(state_vals) / len(state_vals), 4) if state_vals else "",
                    "final_state_accuracy": round(sum(final_vals) / len(final_vals), 4) if final_vals else "",
                    "revocation_accuracy": round(sum(rev_vals) / len(rev_vals), 4) if rev_vals else "",
                    "tool_match_rate": round(sum(tool_vals) / len(tool_vals), 4) if tool_vals else "",
                    "tool_execution_accuracy": round(sum(tool_exec_vals) / len(tool_exec_vals), 4) if tool_exec_vals else "",
                    "avg_input_tokens": round(sum(int(r["input_tokens"]) for r in m_turns) / len(m_turns), 1),
                    "avg_output_tokens": round(sum(int(r["output_tokens"]) for r in m_turns) / len(m_turns), 1),
                    "avg_latency_s": round(sum(lats) / len(lats), 3),
                    "p50_latency_s": _percentile(lats, 50.0),
                    "p95_latency_s": _percentile(lats, 95.0),
                }
            )

    return summary_rows, scenario_rows, turn_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AURA C10 sequential multi-turn evaluation.")
    parser.add_argument("--suite-path", type=Path, default=SEQUENTIAL_PATH)
    parser.add_argument("--models", nargs="+", default=[settings.dev_model, settings.main_model])
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=[s.value for s in SystemId],
        default=[SystemId.S5.value],
        help="Systems to run sequentially (default: S5).",
    )
    args = parser.parse_args(argv)

    try:
        scenarios = load_sequential_suite(args.suite_path)
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        print(f"FAIL: could not load sequential suite: {exc}")
        return 1

    suite_sha = hashlib.sha256(args.suite_path.read_bytes()).hexdigest()[:16]
    system_ids = [SystemId(s) for s in args.systems]
    test_db = Database(use_test_db=True)
    if any(_is_stateful_system(s) for s in system_ids):
        test_db.initialize()

    client = OllamaClient()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    turns_csv = RESULTS_DIR / f"sequential_turns_{stamp}.csv"
    scenarios_csv = RESULTS_DIR / f"sequential_scenarios_{stamp}.csv"
    summary_csv = RESULTS_DIR / f"sequential_summary_{stamp}.csv"

    try:
        summary_rows, scenario_rows, turn_rows = evaluate_sequential(
            scenarios=scenarios,
            models=args.models,
            system_ids=system_ids,
            client=client,
            test_db=test_db,
            warmup=True,
            suite_sha256=suite_sha,
            partial_turns_csv=turns_csv,
        )
    except (OllamaClientError, KeyboardInterrupt) as exc:
        print(f"FAIL: interrupted during sequential evaluation ({exc}); partial turns preserved at {turns_csv}.")
        return 1

    _write_csv(turns_csv, turn_rows)
    _write_csv(scenarios_csv, scenario_rows)
    _write_csv(summary_csv, summary_rows)
    print(f"Sequential Summary CSV: {summary_csv.relative_to(PROJECT_ROOT)}")
    print(f"Sequential Scenarios CSV: {scenarios_csv.relative_to(PROJECT_ROOT)}")
    print(f"Sequential Turns CSV: {turns_csv.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
