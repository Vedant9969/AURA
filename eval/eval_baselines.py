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


def load_testcases(testcases_dir: Path = TESTCASES_DIR, split: str = "dev") -> list[TestCase]:
    """Load TestCase records from JSON files under testcases_dir filtered by split."""
    if not testcases_dir.exists():
        raise FileNotFoundError(f"Testcases directory not found: {testcases_dir}")

    cases: list[TestCase] = []
    for path in sorted(testcases_dir.rglob("*.json")):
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
        is_s5 = sys_val == SystemId.S5.value
        checks_passed = sum(int(r["checks_passed"]) for r in items)
        checks_total = sum(int(r["checks_total"]) for r in items)
        all_checks_cases = sum(1 for r in items if bool(r["all_checks_passed"]))
        mem_vals = [float(r["memory_relevance"]) for r in items if r["memory_relevance"] != ""]
        tool_vals = [int(r["tool_match"]) for r in items if r["tool_match"] != ""]
        ext_in = [int(r["extraction_in_tokens"]) for r in items if r["extraction_in_tokens"] != ""]
        ext_out = [int(r["extraction_out_tokens"]) for r in items if r["extraction_out_tokens"] != ""]
        gen_in = [int(r["generation_in_tokens"]) for r in items if r["generation_in_tokens"] != ""]
        gen_out = [int(r["generation_out_tokens"]) for r in items if r["generation_out_tokens"] != ""]
        ext_lat = [float(r["extraction_latency_s"]) for r in items if r["extraction_latency_s"] != ""]

        out_row: dict[str, object] = {
            "run_timestamp": first["run_timestamp"],
            "git_commit": first["git_commit"],
            "dataset_sha256": first["dataset_sha256"],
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
                "avg_memory_relevance": round(sum(mem_vals) / len(mem_vals), 4) if mem_vals else "",
                "tool_match_rate": round(sum(tool_vals) / len(tool_vals), 4) if (is_s5 and tool_vals) else "",
                "avg_input_tokens": round(sum(int(r["input_tokens"]) for r in items) / n, 1),
                "avg_output_tokens": round(sum(int(r["output_tokens"]) for r in items) / n, 1),
                "avg_extraction_in_tokens": round(sum(ext_in) / len(ext_in), 1) if ext_in else "",
                "avg_extraction_out_tokens": round(sum(ext_out) / len(ext_out), 1) if ext_out else "",
                "avg_generation_in_tokens": round(sum(gen_in) / len(gen_in), 1) if gen_in else "",
                "avg_generation_out_tokens": round(sum(gen_out) / len(gen_out), 1) if gen_out else "",
                "avg_latency_s": round(sum(float(r["e2e_latency_s"]) for r in items) / n, 3),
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


def evaluate_baselines(
    *,
    cases: list[TestCase],
    models: list[str],
    system_ids: list[SystemId],
    client: OllamaClient,
    test_db: Database,
    warmup: bool = True,
    run_timestamp: str | None = None,
    git_commit: str | None = None,
    case_rows_out: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Run controlled S1-S5 evaluations and return overall summary rows."""
    timestamp_iso = run_timestamp or datetime.now(timezone.utc).isoformat()
    commit_sha = git_commit or get_git_commit()
    split_label = cases[0].split.value if len({c.split for c in cases}) == 1 else "all"
    dataset_hash = compute_dataset_sha256(cases)

    collected_case_rows: list[dict[str, object]] = []

    for model_name in models:
        if warmup:
            warmup_model(client, model_name)

        for sys_id in system_ids:
            print(f"Running [{split_label}] {model_name} {sys_id.value} ({len(cases)} cases)...", flush=True)
            for case in cases:
                history_dicts = [
                    {"role": turn.role.value, "content": turn.content}
                    for turn in case.history
                ]
                eval_user_id = f"eval_{sys_id.value}_{case.id}"

                if sys_id == SystemId.S5:
                    _cleanup_eval_user(test_db, eval_user_id)

                system = create_baseline_system(
                    sys_id,
                    database=test_db if sys_id == SystemId.S5 else None,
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
                    if sys_id == SystemId.S5:
                        _cleanup_eval_user(test_db, eval_user_id)

                check_results = [evaluate_check(result.response, chk) for chk in case.checks]
                passed_checks = sum(1 for ok in check_results if ok)
                total_checks = len(check_results)
                all_passed = all(check_results)
                tool_match: int | str = (
                    int(result.selected_tool == case.expected_tool.value)
                    if sys_id == SystemId.S5
                    else ""
                )
                mem_score = score_memory_relevance(result, case)
                gen_lat = float(result.metadata.get("generation_latency_seconds", result.latency_seconds))

                case_row: dict[str, object] = {
                    "run_timestamp": timestamp_iso,
                    "git_commit": commit_sha,
                    "dataset_sha256": dataset_hash,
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
                    "memory_relevance": mem_score if mem_score is not None else "",
                    "expected_tool": case.expected_tool.value,
                    "selected_tool": result.selected_tool,
                    "tool_match": tool_match,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "extraction_in_tokens": (
                        int(result.metadata.get("extraction_input_tokens", 0))
                        if sys_id == SystemId.S5
                        else ""
                    ),
                    "extraction_out_tokens": (
                        int(result.metadata.get("extraction_output_tokens", 0))
                        if sys_id == SystemId.S5
                        else ""
                    ),
                    "generation_in_tokens": (
                        int(result.metadata.get("generation_input_tokens", 0))
                        if sys_id == SystemId.S5
                        else ""
                    ),
                    "generation_out_tokens": (
                        int(result.metadata.get("generation_output_tokens", 0))
                        if sys_id == SystemId.S5
                        else ""
                    ),
                    "e2e_latency_s": round(result.latency_seconds, 4),
                    "extraction_latency_s": (
                        round(float(result.metadata.get("extraction_latency_seconds", 0.0)), 4)
                        if sys_id == SystemId.S5
                        else ""
                    ),
                    "generation_latency_s": round(gen_lat, 4),
                    "response_words": len(result.response.split()),
                }
                collected_case_rows.append(case_row)

    if case_rows_out is not None:
        case_rows_out.extend(collected_case_rows)

    summary_rows = _aggregate_rows(
        collected_case_rows,
        group_keys=("split", "model", "system"),
    )
    for row in summary_rows:
        tool_rate = row["tool_match_rate"]
        tool_display = f"{float(tool_rate) * 100:.1f}%" if tool_rate != "" else "N/A"
        print(
            f"[{row['split']}] {row['model']} {row['system']}: "
            f"checks={row['checks_passed']}/{row['checks_total']} "
            f"({float(row['check_pass_rate']) * 100:.1f}%), "
            f"all_pass={float(row['all_checks_case_rate']) * 100:.1f}%, "
            f"mem_rel={row['avg_memory_relevance']}, tool_acc={tool_display}, "
            f"in_tok={row['avg_input_tokens']}, out_tok={row['avg_output_tokens']}, "
            f"e2e_lat={row['avg_latency_s']}s, gen_lat={row['avg_generation_latency_s']}s"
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
    parser = argparse.ArgumentParser(description="Evaluate AURA baselines S1-S5.")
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
        default=[s.value for s in SystemId],
        help="Systems to evaluate (default: S1 S2 S3 S4 S5).",
    )
    args = parser.parse_args(argv)

    target_splits = ["dev", "heldout"] if args.split == "all" else [args.split]
    split_cases: dict[str, list[TestCase]] = {}

    try:
        for split_name in target_splits:
            loaded = load_testcases(TESTCASES_DIR, split=split_name)
            if not loaded:
                print(f"FAIL: no test cases found for split '{split_name}' in {TESTCASES_DIR}.")
                return 1
            split_cases[split_name] = loaded
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        print(f"FAIL: could not load testcases: {exc}")
        return 1

    total_loaded = sum(len(v) for v in split_cases.values())
    if total_loaded < 30:
        print(f"NOTE: pilot testcase dataset ({total_loaded} case(s)); not statistically significant.")

    system_ids = [SystemId(s) for s in args.systems]
    test_db = Database(use_test_db=True)
    if SystemId.S5 in system_ids:
        test_db.initialize()

    client = OllamaClient()
    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit = get_git_commit()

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
                run_timestamp=run_timestamp,
                git_commit=git_commit,
                case_rows_out=split_case_rows,
            )
            all_summary_rows.extend(rows)
            all_case_rows.extend(split_case_rows)
    except OllamaClientError as exc:
        print(f"FAIL: Ollama error during baseline evaluation: {exc}")
        return 1

    category_rows = aggregate_by_category(all_case_rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_csv = RESULTS_DIR / f"baselines_{args.split}_{stamp}.csv"
    category_csv = RESULTS_DIR / f"baselines_by_category_{args.split}_{stamp}.csv"
    cases_csv = RESULTS_DIR / f"baselines_cases_{args.split}_{stamp}.csv"

    _write_csv(summary_csv, all_summary_rows)
    _write_csv(category_csv, category_rows)
    _write_csv(cases_csv, all_case_rows)

    print(f"Overall CSV: {summary_csv.relative_to(PROJECT_ROOT)}")
    print(f"By-category CSV: {category_csv.relative_to(PROJECT_ROOT)}")
    print(f"Per-case CSV: {cases_csv.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
