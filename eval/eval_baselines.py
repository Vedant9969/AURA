"""Evaluate controlled configurations S1-S5 on TestCase datasets."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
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


def evaluate_baselines(
    *,
    cases: list[TestCase],
    models: list[str],
    system_ids: list[SystemId],
    client: OllamaClient,
    test_db: Database,
    warmup: bool = True,
    run_timestamp: str | None = None,
) -> list[dict[str, object]]:
    """Run controlled S1-S5 evaluations and return summary rows."""
    rows: list[dict[str, object]] = []
    timestamp_iso = run_timestamp or datetime.now(timezone.utc).isoformat()

    for model_name in models:
        if warmup:
            warmup_model(client, model_name)

        for sys_id in system_ids:
            total_checks = 0
            passed_checks = 0
            all_checks_cases = 0
            tool_matches = 0
            mem_scores: list[float] = []
            in_tokens: list[int] = []
            out_tokens: list[int] = []
            ext_in_tokens: list[int] = []
            ext_out_tokens: list[int] = []
            gen_in_tokens: list[int] = []
            gen_out_tokens: list[int] = []
            latencies: list[float] = []
            ext_latencies: list[float] = []
            gen_latencies: list[float] = []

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
                total_checks += len(check_results)
                passed_checks += sum(1 for ok in check_results if ok)
                if all(check_results):
                    all_checks_cases += 1

                if sys_id == SystemId.S5 and result.selected_tool == case.expected_tool.value:
                    tool_matches += 1

                mem_score = score_memory_relevance(result, case)
                if mem_score is not None:
                    mem_scores.append(mem_score)

                in_tokens.append(result.input_tokens)
                out_tokens.append(result.output_tokens)
                latencies.append(result.latency_seconds)
                gen_latencies.append(
                    float(result.metadata.get("generation_latency_seconds", result.latency_seconds))
                )

                if sys_id == SystemId.S5:
                    ext_in_tokens.append(int(result.metadata.get("extraction_input_tokens", 0)))
                    ext_out_tokens.append(int(result.metadata.get("extraction_output_tokens", 0)))
                    gen_in_tokens.append(int(result.metadata.get("generation_input_tokens", 0)))
                    gen_out_tokens.append(int(result.metadata.get("generation_output_tokens", 0)))
                    ext_latencies.append(float(result.metadata.get("extraction_latency_seconds", 0.0)))

            n = len(cases)
            tool_rate: float | str = round(tool_matches / n, 4) if (n and sys_id == SystemId.S5) else ""
            row: dict[str, object] = {
                "run_timestamp": timestamp_iso,
                "split": cases[0].split.value if len({c.split for c in cases}) == 1 else "all",
                "model": model_name,
                "system": sys_id.value,
                "temperature": GENERATION_OPTIONS["temperature"],
                "seed": GENERATION_OPTIONS["seed"],
                "num_ctx": GENERATION_OPTIONS["num_ctx"],
                "cases": n,
                "checks_passed": passed_checks,
                "checks_total": total_checks,
                "check_pass_rate": round(passed_checks / total_checks, 4) if total_checks else 0.0,
                "all_checks_case_rate": round(all_checks_cases / n, 4) if n else 0.0,
                "avg_memory_relevance": round(sum(mem_scores) / len(mem_scores), 4) if mem_scores else "",
                "tool_match_rate": tool_rate,
                "avg_input_tokens": round(sum(in_tokens) / n, 1) if n else 0.0,
                "avg_output_tokens": round(sum(out_tokens) / n, 1) if n else 0.0,
                "avg_extraction_in_tokens": round(sum(ext_in_tokens) / n, 1) if ext_in_tokens else "",
                "avg_extraction_out_tokens": round(sum(ext_out_tokens) / n, 1) if ext_out_tokens else "",
                "avg_generation_in_tokens": round(sum(gen_in_tokens) / n, 1) if gen_in_tokens else "",
                "avg_generation_out_tokens": round(sum(gen_out_tokens) / n, 1) if gen_out_tokens else "",
                "avg_latency_s": round(sum(latencies) / n, 3) if n else 0.0,
                "avg_extraction_latency_s": round(sum(ext_latencies) / n, 3) if ext_latencies else "",
                "avg_generation_latency_s": round(sum(gen_latencies) / n, 3) if gen_latencies else 0.0,
            }
            rows.append(row)
            tool_display = f"{float(tool_rate) * 100:.1f}%" if tool_rate != "" else "N/A"
            print(
                f"[{row['split']}] {model_name} {sys_id.value}: "
                f"checks={passed_checks}/{total_checks} ({float(row['check_pass_rate']) * 100:.1f}%), "
                f"mem_rel={row['avg_memory_relevance']}, tool_acc={tool_display}, "
                f"in_tok={row['avg_input_tokens']}, out_tok={row['avg_output_tokens']}, "
                f"e2e_lat={row['avg_latency_s']}s, gen_lat={row['avg_generation_latency_s']}s"
            )

    return rows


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

    try:
        cases = load_testcases(TESTCASES_DIR, split=args.split)
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        print(f"FAIL: could not load testcases: {exc}")
        return 1

    if not cases:
        print(f"FAIL: no test cases found for split '{args.split}' in {TESTCASES_DIR}.")
        return 1

    if len(cases) < 5:
        print(f"NOTE: small testcase dataset ({len(cases)} case(s)); results are illustrative only.")

    system_ids = [SystemId(s) for s in args.systems]
    test_db = Database(use_test_db=True)
    if SystemId.S5 in system_ids:
        test_db.initialize()

    client = OllamaClient()
    run_timestamp = datetime.now(timezone.utc).isoformat()
    try:
        rows = evaluate_baselines(
            cases=cases,
            models=args.models,
            system_ids=system_ids,
            client=client,
            test_db=test_db,
            warmup=True,
            run_timestamp=run_timestamp,
        )
    except OllamaClientError as exc:
        print(f"FAIL: Ollama error during baseline evaluation: {exc}")
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"baselines_{args.split}_{stamp}.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results written to: {csv_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
