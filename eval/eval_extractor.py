"""Evaluate StateExtractor and rule_extractor on dev/heldout extraction splits."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aura.config import settings  # noqa: E402
from aura.extractor import StateExtractor  # noqa: E402
from aura.llm.ollama_client import OllamaClient, OllamaClientError  # noqa: E402
from aura.rule_extractor import extract_with_rules  # noqa: E402
from aura.schemas import ExtractionCategory, ExtractionExample, StateOperation  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "extraction"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
SPLIT_FILES: dict[str, Path] = {
    "dev": DATA_DIR / "eval_dev.json",
    "heldout": DATA_DIR / "eval_heldout.json",
}
CATEGORIES = [cat.value for cat in ExtractionCategory]


def _op_signature(ops: list[StateOperation]) -> list[tuple[str | None, str | None, str | None, str]]:
    tuples = [
        (
            op.field.value if op.field is not None else None,
            op.value,
            op.scope.value if op.scope is not None else None,
            op.operation.value,
        )
        for op in ops
    ]
    return sorted(tuples, key=lambda item: tuple("" if part is None else part for part in item))


def _load_examples(path: Path) -> list[ExtractionExample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON list.")
    return [ExtractionExample.model_validate(item) for item in raw]


def _evaluate_rule_based(split_name: str, examples: list[ExtractionExample]) -> dict[str, object]:
    cat_total: dict[str, int] = defaultdict(int)
    cat_correct: dict[str, int] = defaultdict(int)
    latencies: list[float] = []
    exact_matches = 0

    for ex in examples:
        started = perf_counter()
        pred = extract_with_rules(ex.message, ex.prior_state)
        latencies.append(perf_counter() - started)

        cat = ex.category.value
        cat_total[cat] += 1
        if _op_signature(pred) == _op_signature(ex.expected_operations):
            exact_matches += 1
            cat_correct[cat] += 1

    total = len(examples)
    row: dict[str, object] = {
        "split": split_name,
        "model": "rule_based",
        "total": total,
        "exact_match_count": exact_matches,
        "exact_match_accuracy": round(exact_matches / total, 4) if total else 0.0,
        "json_valid_first_try_rate": "",
        "retry_rate": "",
        "fallback_rate": 1.0,
        "avg_input_tokens": 0.0,
        "avg_latency_s": round(sum(latencies) / total, 4) if total else 0.0,
    }
    for cat in CATEGORIES:
        row[f"acc_{cat}"] = (
            round(cat_correct[cat] / cat_total[cat], 4) if cat_total[cat] else ""
        )
    return row


def _evaluate_model(
    split_name: str,
    model_name: str,
    examples: list[ExtractionExample],
    client: OllamaClient,
) -> dict[str, object]:
    extractor = StateExtractor(client=client, model=model_name)
    cat_total: dict[str, int] = defaultdict(int)
    cat_correct: dict[str, int] = defaultdict(int)

    exact_matches = 0
    first_try_valid = 0
    retried = 0
    fallbacks = 0
    input_tokens: list[int] = []
    latencies: list[float] = []

    for ex in examples:
        result = extractor.extract(ex.message, ex.prior_state)
        cat = ex.category.value
        cat_total[cat] += 1

        if _op_signature(result.operations) == _op_signature(ex.expected_operations):
            exact_matches += 1
            cat_correct[cat] += 1

        if result.retries == 0 and not result.used_fallback:
            first_try_valid += 1
        if result.retries > 0:
            retried += 1
        if result.used_fallback:
            fallbacks += 1

        input_tokens.append(result.input_tokens)
        latencies.append(result.latency_seconds)

    total = len(examples)
    row: dict[str, object] = {
        "split": split_name,
        "model": model_name,
        "total": total,
        "exact_match_count": exact_matches,
        "exact_match_accuracy": round(exact_matches / total, 4) if total else 0.0,
        "json_valid_first_try_rate": round(first_try_valid / total, 4) if total else 0.0,
        "retry_rate": round(retried / total, 4) if total else 0.0,
        "fallback_rate": round(fallbacks / total, 4) if total else 0.0,
        "avg_input_tokens": round(sum(input_tokens) / total, 1) if total else 0.0,
        "avg_latency_s": round(sum(latencies) / total, 3) if total else 0.0,
    }
    for cat in CATEGORIES:
        row[f"acc_{cat}"] = (
            round(cat_correct[cat] / cat_total[cat], 4) if cat_total[cat] else ""
        )
    return row


def _print_row(row: dict[str, object]) -> None:
    acc = float(row["exact_match_accuracy"]) * 100
    first_try = (
        f"{float(row['json_valid_first_try_rate']) * 100:.1f}%"
        if row["json_valid_first_try_rate"] != ""
        else "N/A"
    )
    retry = f"{float(row['retry_rate']) * 100:.1f}%" if row["retry_rate"] != "" else "N/A"
    fallback = f"{float(row['fallback_rate']) * 100:.1f}%"
    cat_parts = [
        f"{cat}={float(row[f'acc_{cat}']) * 100:.0f}%"
        for cat in CATEGORIES
        if row[f"acc_{cat}"] != ""
    ]
    print(
        f"[{row['split']}] {row['model']}: "
        f"acc={row['exact_match_count']}/{row['total']} ({acc:.1f}%), "
        f"first_try={first_try}, retry={retry}, fallback={fallback}, "
        f"avg_in_tok={row['avg_input_tokens']}, avg_lat={row['avg_latency_s']}s | "
        + ", ".join(cat_parts)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate AURA StateExtractor.")
    parser.add_argument(
        "--split",
        choices=("dev", "heldout", "all"),
        default="dev",
        help="Dataset split to evaluate (default: dev).",
    )
    args = parser.parse_args(argv)

    target_splits = ["dev", "heldout"] if args.split == "all" else [args.split]
    datasets: dict[str, list[ExtractionExample]] = {}

    for split_name in target_splits:
        path = SPLIT_FILES[split_name]
        if not path.exists():
            print(f"FAIL: eval file missing for split '{split_name}': {path}")
            return 1
        try:
            examples = _load_examples(path)
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            print(f"FAIL: could not load {path}: {exc}")
            return 1
        if not examples:
            print(f"FAIL: eval file is empty: {path}")
            return 1
        datasets[split_name] = examples

    client = OllamaClient()
    rows: list[dict[str, object]] = []
    try:
        for split_name, examples in datasets.items():
            for model_name in (settings.dev_model, settings.main_model):
                row = _evaluate_model(split_name, model_name, examples, client)
                rows.append(row)
                _print_row(row)
            ref_row = _evaluate_rule_based(split_name, examples)
            rows.append(ref_row)
            _print_row(ref_row)
    except OllamaClientError as exc:
        print(f"FAIL: Ollama error during evaluation: {exc}")
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"extractor_{args.split}_{stamp}.csv"
    fieldnames = [
        "split",
        "model",
        "total",
        "exact_match_count",
        "exact_match_accuracy",
        "json_valid_first_try_rate",
        "retry_rate",
        "fallback_rate",
        "avg_input_tokens",
        "avg_latency_s",
        *[f"acc_{cat}" for cat in CATEGORIES],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results written to: {csv_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
