"""Benchmark structured preference extraction on AURA's two configured models."""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from aura.config import settings  # noqa: E402
from aura.llm.ollama_client import OllamaClient, OllamaClientError  # noqa: E402


class PreferenceExtraction(BaseModel):
    field: Literal["answer_length", "knowledge_level", "language", "none"]
    value: str
    scope: Literal["long_term", "temporary"]


MESSAGES = [
    "From now on, give me concise answers.",
    "Explain recursion in detail this time.",
    "What is the capital of France?",
    "I'm a beginner, please keep it simple.",
]
SYSTEM_PROMPT = (
    "Extract exactly one user preference from the message. Use 'none' when no preference "
    "is expressed; then use an empty value and temporary scope."
)


def main() -> None:
    client = OllamaClient()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "eval" / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"bench_{timestamp}.csv"
    rows: list[dict[str, object]] = []

    for model in (settings.dev_model, settings.main_model):
        print(f"\nModel: {model}")
        for message in MESSAGES:
            print(f"  Message: {message}")
            row: dict[str, object] = {"model": model, "message": message, "valid": False}
            try:
                parsed = client.chat_structured(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": message},
                    ],
                    schema=PreferenceExtraction,
                    model=model,
                )
                result = client.last_response
                assert result is not None
                row.update(
                    field=parsed.field,
                    value=parsed.value,
                    scope=parsed.scope,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    latency_seconds=result.latency_seconds,
                    tokens_per_second=result.tokens_per_second,
                    valid=True,
                    error="",
                )
                print(f"  Parsed: {parsed.model_dump()}")
                print(f"  Tokens/sec: {result.tokens_per_second:.2f}")
            except OllamaClientError as exc:
                row.update(error=str(exc), tokens_per_second=0.0)
                print(f"  Invalid output / request error: {exc}")
            rows.append(row)

    _write_results(output_path, rows)
    print("\nSummary")
    for model in (settings.dev_model, settings.main_model):
        model_rows = [row for row in rows if row["model"] == model]
        valid_rows = [row for row in model_rows if row["valid"]]
        average = sum(float(row["tokens_per_second"]) for row in valid_rows) / len(valid_rows) if valid_rows else 0.0
        invalid = len(model_rows) - len(valid_rows)
        print(f"  {model}: avg tokens/sec={average:.2f}, invalid outputs={invalid}")
    print(f"Results written to: {output_path.relative_to(PROJECT_ROOT)}")


def _write_results(path: Path, rows: list[dict[str, object]]) -> None:
    columns = [
        "model", "message", "field", "value", "scope", "input_tokens", "output_tokens",
        "latency_seconds", "tokens_per_second", "valid", "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
