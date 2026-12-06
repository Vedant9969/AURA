"""Evaluate controlled configurations S1-S5 on TestCase datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aura.baselines import BaselineResult, SystemId, create_baseline_system  # noqa: E402
from aura.config import GENERATION_OPTIONS, settings  # noqa: E402
from aura.db import Database  # noqa: E402
from aura.llm.ollama_client import OllamaClient, OllamaClientError  # noqa: E402
from aura.schemas import CheckType, ResponseCheck, TestCase  # noqa: E402

TESTCASES_DIR = PROJECT_ROOT / "data" / "testcases"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"\d")


def evaluate_check(response: str, check: ResponseCheck) -> bool:
    """Evaluate a deterministic ResponseCheck against a generated response.

    Note: CheckType.language uses a lightweight Unicode script heuristic
    (Devanagari vs Latin/numeric), not full NLP language detection.
    """
    if check.type == CheckType.max_words:
        return len(response.split()) <= int(check.value)
    if check.type == CheckType.min_words:
        return len(response.split()) >= int(check.value)
    if check.type == CheckType.contains:
        return str(check.value).lower() in response.lower()
    if check.type == CheckType.not_contains:
        return str(check.value).lower() not in response.lower()
    if check.type == CheckType.language:
        lang = str(check.value)
        has_devanagari = bool(_DEVANAGARI_RE.search(response))
        if lang == "Hindi":
            return has_devanagari
        if lang == "English":
            if has_devanagari or not response.strip():
                return False
            has_latin = bool(_LATIN_RE.search(response))
            is_numeric_ascii = bool(_DIGIT_RE.search(response)) and response.isascii()
            return has_latin or is_numeric_ascii
    return False


def _snippet_matches_state_pair(snippet: str, field: str, value: str) -> bool:
    """Require both field and value tokens in the same snippet to prevent false positives."""
    lowered = snippet.lower()
    field_pattern = re.compile(rf"\b{re.escape(field.lower())}\b")
    value_pattern = re.compile(rf"\b{re.escape(value.lower())}\b")
    return bool(field_pattern.search(lowered) and value_pattern.search(lowered))


def score_memory_relevance(result: BaselineResult, case: TestCase) -> float | None:
    """Compute recall of active expected_state pairs in retrieved memory."""
    expected_pairs = [
        (item.field.value, item.value)
        for item in case.expected_state
        if item.active
    ]
    if not expected_pairs:
        return None

    if result.system_id in (SystemId.S1, SystemId.S2):
        return 0.0

    if result.system_id == SystemId.S3:
        snippets = [
            str(match.get("text", ""))
            for match in result.metadata.get("rag_matches", [])
        ]
        if not snippets:
            return 0.0
        hits = sum(
            1
            for field, val in expected_pairs
            if any(_snippet_matches_state_pair(snippet, field, val) for snippet in snippets)
        )
        return round(hits / len(expected_pairs), 4)

    retrieved_pairs = {(ref.field.value, ref.value) for ref in result.retrieved_memory}
    hits = sum(1 for pair in expected_pairs if pair in retrieved_pairs)
    return round(hits / len(expected_pairs), 4)


def compute_dataset_sha256(cases: list[TestCase]) -> str:
    """Compute a stable SHA-256 fingerprint over sorted TestCase records."""
    canonical = json.dumps(
        [case.model_dump(mode="json") for case in sorted(cases, key=lambda c: c.id)],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def get_git_commit() -> str:
    """Return short Git commit hash if available, else 'unknown'."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def _percentile(sorted_vals: list[float], q: float) -> float | str:
    """Compute linear-interpolated percentile q in [0, 100], or '' if empty."""
    if not sorted_vals:
        return ""
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(val, 3)


def load_testcases(
    testcases_dir: Path = TESTCASES_DIR,
    split: str = "dev",
    *,
    suite: str | None = None,
) -> list[TestCase]:
    """Load TestCase records filtered by split and explicit suite ('pilot' or 'full')."""
    if not testcases_dir.exists():
        raise FileNotFoundError(f"Testcases directory not found: {testcases_dir}")

    if suite == "full":
        target_dir = testcases_dir / "full"
        if not target_dir.exists():
            raise FileNotFoundError(f"Full suite directory not found: {target_dir}")
        json_files = sorted(target_dir.glob("*.json"))
    elif suite == "pilot" or (suite is None and testcases_dir.resolve() == TESTCASES_DIR.resolve()):
        # Non-recursive top-level load preserves C7 pilot isolation when full/ or sequential/ exist.
        json_files = sorted(testcases_dir.glob("*.json"))
    else:
        json_files = sorted(testcases_dir.rglob("*.json"))

    cases: list[TestCase] = []
    for path in json_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else [payload]
        for raw in records:
            case = TestCase.model_validate(raw)
            if split == "all" or case.split.value == split:
                cases.append(case)
    return cases


def _cleanup_eval_user(db: Database, user_id: str) -> None:
    assert "test" in db.safe_url.rsplit("/", 1)[-1].lower()
    with db.transaction() as conn:
        conn.execute("DELETE FROM state_items WHERE user_id = %s", (user_id,))


def warmup_model(client: OllamaClient, model_name: str) -> None:
    """Send one untimed warm-up request per model so VRAM loading does not skew S1."""
    client.chat([{"role": "user", "content": "Reply with ok."}], model=model_name)


def _aggregate_rows(
    case_rows: list[dict[str, object]],
    *,
    group_keys: tuple[str, ...],
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in case_rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)

    aggregated: list[dict[str, object]] = []
    for _, items in grouped.items():
        first = items[0]
        n = len(items)
        sys_val = str(first["system"])
        is_stateful = sys_val in {
            SystemId.S5.value,
            SystemId.A1.value,
            SystemId.A2.value,
            SystemId.A3.value,
            SystemId.A4.value,
            SystemId.A5.value,
        }
        has_tools = sys_val in {
            SystemId.S5.value,
            SystemId.A1.value,
            SystemId.A2.value,
            SystemId.A3.value,
            SystemId.A4.value,
        }
        has_mem_retrieval = sys_val not in {SystemId.S1.value, SystemId.S2.value}

        checks_passed = sum(int(r["checks_passed"]) for r in items)
        checks_total = sum(int(r["checks_total"]) for r in items)
        all_checks_cases = sum(1 for r in items if bool(r["all_checks_passed"]))
        mem_vals = [float(r["memory_relevance"]) for r in items if r["memory_relevance"] != ""]
        mem_eval_vals = [
            float(r["memory_relevance_evaluated"])
            for r in items
            if r.get("memory_relevance_evaluated", "") != ""
        ]
        state_vals = [int(r["final_state_match"]) for r in items if r.get("final_state_match", "") != ""]
        pref_state_vals = [
            int(r["final_state_match"])
            for r in items
            if r.get("final_state_match", "") != ""
            and r.get("category") in {"latest_preference", "preference_evolution"}
        ]
        conflict_state_vals = [
            int(r["final_state_match"])
            for r in items
            if r.get("final_state_match", "") != ""
            and r.get("category") == "conflict_resolution"
        ]
        tool_vals = [int(r["tool_match"]) for r in items if r["tool_match"] != ""]
        tool_exec_vals = [
            int(r["tool_execution_ok"]) for r in items if r.get("tool_execution_ok", "") != ""
        ]
        latencies = sorted(float(r["e2e_latency_s"]) for r in items)

        ext_in = [int(r["extraction_in_tokens"]) for r in items if r["extraction_in_tokens"] != ""]
        ext_out = [int(r["extraction_out_tokens"]) for r in items if r["extraction_out_tokens"] != ""]
        gen_in = [int(r["generation_in_tokens"]) for r in items if r["generation_in_tokens"] != ""]
        gen_out = [int(r["generation_out_tokens"]) for r in items if r["generation_out_tokens"] != ""]
        ext_lat = [float(r["extraction_latency_s"]) for r in items if r["extraction_latency_s"] != ""]

        out_row: dict[str, object] = {
            "run_timestamp": first["run_timestamp"],
            "git_commit": first["git_commit"],
            "dataset_sha256": first["dataset_sha256"],
            "suite": first.get("suite", "pilot"),
            "split": first["split"],
            "model": first["model"],
            "system": sys_val,
        }
        if "category" in group_keys:
            out_row["category"] = first["category"]

        out_row.update(
            {
                "temperature": first["temperature"],
                "seed": first["seed"],
                "num_ctx": first["num_ctx"],
                "warmup_enabled": first["warmup_enabled"],
                "cases": n,
                "checks_passed": checks_passed,
                "checks_total": checks_total,
                "check_pass_rate": round(checks_passed / checks_total, 4) if checks_total else 0.0,
                "all_checks_case_rate": round(all_checks_cases / n, 4) if n else 0.0,
                "state_applicable_cases": len(state_vals) if is_stateful else 0,
                "final_state_accuracy": round(sum(state_vals) / len(state_vals), 4) if (is_stateful and state_vals) else "",
                "pref_update_applicable_cases": len(pref_state_vals) if is_stateful else 0,
                "pref_update_accuracy": round(sum(pref_state_vals) / len(pref_state_vals), 4) if (is_stateful and pref_state_vals) else "",
                "conflict_applicable_cases": len(conflict_state_vals) if is_stateful else 0,
                "conflict_resolution_accuracy": round(sum(conflict_state_vals) / len(conflict_state_vals), 4) if (is_stateful and conflict_state_vals) else "",
                "memory_retrieval_status": "evaluated" if has_mem_retrieval else "structural_none",
                "memory_applicable_cases": len(mem_eval_vals) if has_mem_retrieval else 0,
                "avg_memory_relevance": round(sum(mem_vals) / len(mem_vals), 4) if mem_vals else "",
                "avg_memory_relevance_applicable": round(sum(mem_eval_vals) / len(mem_eval_vals), 4) if (has_mem_retrieval and mem_eval_vals) else "",
                "tool_applicable_cases": len(tool_vals) if has_tools else 0,
                "tool_match_rate": round(sum(tool_vals) / len(tool_vals), 4) if (has_tools and tool_vals) else "",
                "tool_exec_applicable_cases": len(tool_exec_vals) if has_tools else 0,
                "tool_execution_accuracy": round(sum(tool_exec_vals) / len(tool_exec_vals), 4) if (has_tools and tool_exec_vals) else "",
                "avg_input_tokens": round(sum(int(r["input_tokens"]) for r in items) / n, 1),
                "avg_output_tokens": round(sum(int(r["output_tokens"]) for r in items) / n, 1),
                "avg_extraction_in_tokens": round(sum(ext_in) / len(ext_in), 1) if ext_in else "",
                "avg_extraction_out_tokens": round(sum(ext_out) / len(ext_out), 1) if ext_out else "",
                "avg_generation_in_tokens": round(sum(gen_in) / len(gen_in), 1) if gen_in else "",
                "avg_generation_out_tokens": round(sum(gen_out) / len(gen_out), 1) if gen_out else "",
                "avg_latency_s": round(sum(latencies) / n, 3),
                "p50_latency_s": _percentile(latencies, 50.0),
                "p95_latency_s": _percentile(latencies, 95.0),
                "avg_extraction_latency_s": round(sum(ext_lat) / len(ext_lat), 3) if ext_lat else "",
                "avg_generation_latency_s": round(
                    sum(float(r["generation_latency_s"]) for r in items) / n, 3
                ),
            }
        )
        aggregated.append(out_row)
    return aggregated


def aggregate_by_category(case_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate per-case evaluation records by split, model, system, and category."""
    return _aggregate_rows(
        case_rows,
        group_keys=("split", "model", "system", "category"),
    )


def _is_stateful_system(sys_id: SystemId) -> bool:
    return sys_id in {
        SystemId.S5,
        SystemId.A1,
        SystemId.A2,
        SystemId.A3,
        SystemId.A4,
        SystemId.A5,
    }


def _has_tool_routing(sys_id: SystemId) -> bool:
    return sys_id in {SystemId.S5, SystemId.A1, SystemId.A2, SystemId.A3, SystemId.A4}


def _is_state_applicable(case: TestCase) -> bool:
    """A case has a meaningful state expectation if expected_state is non-empty or it is a revoke case."""
    return bool(case.expected_state) or (
        bool(case.initial_state) and case.category.value == "conflict_resolution"
    )


def _compute_final_state_match(result: BaselineResult, case: TestCase) -> int | str:
    """Return 1/0 for stateful systems on state-applicable cases, or '' (N/A) otherwise."""
    if not _is_stateful_system(result.system_id):
        return ""
    if not _is_state_applicable(case):
        return ""
    expected_set = {
        (item.field.value, item.value, item.scope.value)
        for item in case.expected_state
        if item.active
    }
    actual_list = result.metadata.get("effective_state", [])
    actual_set = {
        (str(item["field"]), str(item["value"]), str(item["scope"]))
        for item in actual_list
    }
    return int(actual_set == expected_set)


def evaluate_baselines(
    *,
    cases: list[TestCase],
    models: list[str],
    system_ids: list[SystemId],
    client: OllamaClient,
    test_db: Database,
    warmup: bool = True,
    suite: str = "pilot",
    run_timestamp: str | None = None,
    git_commit: str | None = None,
    case_rows_out: list[dict[str, object]] | None = None,
    partial_cases_csv: Path | None = None,
) -> list[dict[str, object]]:
    """Run controlled S1-S5 (and optional A1-A5) evaluations and return overall summary rows."""
    timestamp_iso = run_timestamp or datetime.now(timezone.utc).isoformat()
    commit_sha = git_commit or get_git_commit()
    split_label = cases[0].split.value if len({c.split for c in cases}) == 1 else "all"
    dataset_hash = compute_dataset_sha256(cases)
    collected_case_rows: list[dict[str, object]] = []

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
                    f"Running [{suite}:{split_label}] {model_name} {sys_id.value} ({len(cases)} cases)...",
                    flush=True,
                )
                for case in cases:
                    history_dicts = [
                        {"role": turn.role.value, "content": turn.content}
                        for turn in case.history
                    ]
                    eval_user_id = f"eval_{sys_id.value}_{case.id}"

                    if is_stateful:
                        _cleanup_eval_user(test_db, eval_user_id)

                    system = create_baseline_system(
                        sys_id,
                        database=test_db if is_stateful else None,
                        ollama_client=client,
                        model=model_name,
                        static_profile=case.initial_state if sys_id == SystemId.S4 else None,
                    )

                    try:
                        result = system.answer(
                            eval_user_id,
                            case.query,
                            history=history_dicts,
                            initial_state=case.initial_state,
                        )
                    finally:
                        if is_stateful:
                            _cleanup_eval_user(test_db, eval_user_id)

                    check_results = [evaluate_check(result.response, chk) for chk in case.checks]
                    passed_checks = sum(1 for ok in check_results if ok)
                    total_checks = len(check_results)
                    all_passed = all(check_results)
                    tool_match: int | str = (
                        int(result.selected_tool == case.expected_tool.value)
                        if has_tools
                        else ""
                    )
                    tool_exec_ok: int | str = (
                        int(
                            result.selected_tool == case.expected_tool.value
                            and result.metadata.get("tool_status") == "success"
                        )
                        if (has_tools and case.expected_tool.value != "direct_answer")
                        else ""
                    )
                    mem_score = score_memory_relevance(result, case)
                    mem_eval: float | str = (
                        mem_score if (has_mem_retrieval and mem_score is not None) else ""
                    )
                    final_state_match = _compute_final_state_match(result, case)
                    gen_lat = float(result.metadata.get("generation_latency_seconds", result.latency_seconds))

                    case_row: dict[str, object] = {
                        "run_timestamp": timestamp_iso,
                        "git_commit": commit_sha,
                        "dataset_sha256": dataset_hash,
                        "suite": suite,
                        "split": split_label,
                        "case_split": case.split.value,
                        "case_id": case.id,
                        "category": case.category.value,
                        "model": model_name,
                        "system": sys_id.value,
                        "temperature": GENERATION_OPTIONS["temperature"],
                        "seed": GENERATION_OPTIONS["seed"],
                        "num_ctx": GENERATION_OPTIONS["num_ctx"],
                        "warmup_enabled": warmup,
                        "checks_passed": passed_checks,
                        "checks_total": total_checks,
                        "check_pass_rate": round(passed_checks / total_checks, 4) if total_checks else 0.0,
                        "all_checks_passed": all_passed,
                        "state_applicable": _is_state_applicable(case),
                        "final_state_match": final_state_match,
                        "memory_retrieval_applicable": has_mem_retrieval and bool(
                            [i for i in case.expected_state if i.active]
                        ),
                        "memory_relevance": mem_score if mem_score is not None else "",
                        "memory_relevance_evaluated": mem_eval,
                        "expected_tool": case.expected_tool.value,
                        "selected_tool": result.selected_tool,
                        "tool_match": tool_match,
                        "tool_execution_ok": tool_exec_ok,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "extraction_in_tokens": (
                            int(result.metadata.get("extraction_input_tokens", 0))
                            if is_stateful
                            else ""
                        ),
                        "extraction_out_tokens": (
                            int(result.metadata.get("extraction_output_tokens", 0))
                            if is_stateful
                            else ""
                        ),
                        "generation_in_tokens": (
                            int(result.metadata.get("generation_input_tokens", 0))
                            if is_stateful
                            else ""
                        ),
                        "generation_out_tokens": (
                            int(result.metadata.get("generation_output_tokens", 0))
                            if is_stateful
                            else ""
                        ),
                        "e2e_latency_s": round(result.latency_seconds, 4),
                        "extraction_latency_s": (
                            round(float(result.metadata.get("extraction_latency_seconds", 0.0)), 4)
                            if is_stateful
                            else ""
                        ),
                        "generation_latency_s": round(gen_lat, 4),
                        "response_words": len(result.response.split()),
                    }
                    collected_case_rows.append(case_row)
                    if case_rows_out is not None:
                        case_rows_out.append(case_row)
                    if partial_cases_csv is not None:
                        if partial_writer is None:
                            partial_cases_csv.parent.mkdir(parents=True, exist_ok=True)
                            partial_handle = partial_cases_csv.open("w", newline="", encoding="utf-8")
                            partial_writer = csv.DictWriter(partial_handle, fieldnames=list(case_row.keys()))
                            partial_writer.writeheader()
                        partial_writer.writerow(case_row)
                        partial_handle.flush()
    finally:
        if partial_handle is not None:
            partial_handle.close()

    summary_rows = _aggregate_rows(
        collected_case_rows,
        group_keys=("split", "model", "system"),
    )
    for row in summary_rows:
        tool_rate = row["tool_match_rate"]
        tool_display = f"{float(tool_rate) * 100:.1f}%" if tool_rate != "" else "N/A"
        state_rate = row["final_state_accuracy"]
        state_display = f"{float(state_rate) * 100:.1f}%" if state_rate != "" else "N/A"
        print(
            f"[{row['suite']}:{row['split']}] {row['model']} {row['system']}: "
            f"checks={row['checks_passed']}/{row['checks_total']} "
            f"({float(row['check_pass_rate']) * 100:.1f}%), "
            f"all_pass={float(row['all_checks_case_rate']) * 100:.1f}%, "
            f"state_acc={state_display}, "
            f"mem_rel={row['avg_memory_relevance']}, tool_acc={tool_display}, "
            f"in_tok={row['avg_input_tokens']}, out_tok={row['avg_output_tokens']}, "
            f"e2e_lat={row['avg_latency_s']}s (p50={row['p50_latency_s']}s, p95={row['p95_latency_s']}s)"
        )

    return summary_rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate AURA baselines S1-S5 and ablations A1-A5.")
    parser.add_argument(
        "--suite",
        choices=("pilot", "full"),
        default="pilot",
        help="Dataset suite to evaluate (default: pilot).",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "heldout", "all"),
        default="dev",
        help="TestCase split to evaluate (default: dev).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[settings.dev_model, settings.main_model],
        help="Ollama model names to evaluate.",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=[s.value for s in SystemId],
        default=[SystemId.S1.value, SystemId.S2.value, SystemId.S3.value, SystemId.S4.value, SystemId.S5.value],
        help="Systems to evaluate (default: S1 S2 S3 S4 S5).",
    )
    parser.add_argument(
        "--include-ablations",
        action="store_true",
        help="Append A1-A5 ablations to --systems if not already listed.",
    )
    parser.add_argument(
        "--confirm-heldout-frozen",
        action="store_true",
        help="Required for --suite full --split heldout|all; verifies frozen SHA-256 manifest.",
    )
    args = parser.parse_args(argv)

    if args.suite == "full" and args.split in ("heldout", "all"):
        if not args.confirm_heldout_frozen:
            print(
                "FAIL: --suite full with --split heldout|all requires --confirm-heldout-frozen "
                "and frozen SHA-256 verification."
            )
            return 1
        from eval.check_leakage import run_audit

        manifest_path = PROJECT_ROOT / "docs" / "c10_dataset_manifest.md"
        ok, report = run_audit(manifest_path=manifest_path)
        if not ok:
            print(f"FAIL: frozen heldout manifest audit failed: {report['errors']}")
            return 1

    target_splits = ["dev", "heldout"] if args.split == "all" else [args.split]
    split_cases: dict[str, list[TestCase]] = {}

    try:
        for split_name in target_splits:
            loaded = load_testcases(TESTCASES_DIR, split=split_name, suite=args.suite)
            if not loaded:
                print(f"FAIL: no test cases found for suite '{args.suite}' split '{split_name}' in {TESTCASES_DIR}.")
                return 1
            split_cases[split_name] = loaded
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        print(f"FAIL: could not load testcases: {exc}")
        return 1

    total_loaded = sum(len(v) for v in split_cases.values())
    if total_loaded < 30:
        print(f"NOTE: pilot testcase dataset ({total_loaded} case(s)); not statistically significant.")

    selected_names = list(args.systems)
    if args.include_ablations:
        for ab in (SystemId.A1.value, SystemId.A2.value, SystemId.A3.value, SystemId.A4.value, SystemId.A5.value):
            if ab not in selected_names:
                selected_names.append(ab)
    system_ids = [SystemId(s) for s in selected_names]

    test_db = Database(use_test_db=True)
    if any(_is_stateful_system(s) for s in system_ids):
        test_db.initialize()

    client = OllamaClient()
    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit = get_git_commit()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "baselines" if args.suite == "pilot" else f"baselines_{args.suite}"
    summary_csv = RESULTS_DIR / f"{prefix}_{args.split}_{stamp}.csv"
    category_csv = RESULTS_DIR / f"{prefix}_by_category_{args.split}_{stamp}.csv"
    cases_csv = RESULTS_DIR / f"{prefix}_cases_{args.split}_{stamp}.csv"

    all_summary_rows: list[dict[str, object]] = []
    all_case_rows: list[dict[str, object]] = []

    try:
        for split_name, cases in split_cases.items():
            split_case_rows: list[dict[str, object]] = []
            rows = evaluate_baselines(
                cases=cases,
                models=args.models,
                system_ids=system_ids,
                client=client,
                test_db=test_db,
                warmup=True,
                suite=args.suite,
                run_timestamp=run_timestamp,
                git_commit=git_commit,
                case_rows_out=split_case_rows,
                partial_cases_csv=cases_csv,
            )
            all_summary_rows.extend(rows)
            all_case_rows.extend(split_case_rows)
    except (OllamaClientError, KeyboardInterrupt) as exc:
        if all_case_rows:
            _write_csv(summary_csv, _aggregate_rows(all_case_rows, group_keys=("split", "model", "system")))
            _write_csv(category_csv, aggregate_by_category(all_case_rows))
        print(f"FAIL: interrupted during baseline evaluation ({exc}); partial CSV preserved at {cases_csv}.")
        return 1

    category_rows = aggregate_by_category(all_case_rows)
    _write_csv(summary_csv, all_summary_rows)
    _write_csv(category_csv, category_rows)
    _write_csv(cases_csv, all_case_rows)

    print(f"Overall CSV: {summary_csv.relative_to(PROJECT_ROOT)}")
    print(f"By-category CSV: {category_csv.relative_to(PROJECT_ROOT)}")
    print(f"Per-case CSV: {cases_csv.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
