"""Validate all JSON datasets under data/ against AURA Pydantic schemas."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aura.schemas import ExtractionExample, SequentialScenario, TestCase  # noqa: E402


DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def _infer_model(rel_path: Path, item: Any) -> type[BaseModel] | None:
    """Choose the target Pydantic model from path location or record keys."""
    parts = set(rel_path.parts)
    if "sequential" in parts:
        return SequentialScenario
    if "extraction" in parts:
        return ExtractionExample
    if "testcases" in parts:
        return TestCase
    if isinstance(item, dict):
        if "turns" in item:
            return SequentialScenario
        if "expected_operations" in item or "message" in item:
            return ExtractionExample
        if "query" in item or "expected_tool" in item:
            return TestCase
    return None


def _item_id(item: Any) -> str:
    if isinstance(item, dict) and item.get("id") is not None:
        return str(item["id"])
    return "<missing>"


def validate_data(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[dict[str, dict[str, int]], list[str]]:
    """Load and validate every JSON file under data_dir.

    Returns (counts_by_model_and_category, errors).
    """
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    errors: list[str] = []
    seen_ids: dict[str, str] = {}

    if not data_dir.exists():
        return {}, [f"Data directory not found: {data_dir}"]

    json_files = sorted(data_dir.rglob("*.json"))
    if not json_files:
        return {}, [f"No JSON files found under {data_dir}"]

    for json_path in json_files:
        rel_label = json_path.relative_to(data_dir).as_posix()
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{rel_label} (id=<unreadable>): {exc}")
            continue

        records = payload if isinstance(payload, list) else [payload] if isinstance(payload, dict) else None
        if records is None:
            errors.append(f"{rel_label} (id=<invalid>): JSON root must be an object or list of objects.")
            continue

        for raw_item in records:
            item_id = _item_id(raw_item)
            model_cls = _infer_model(json_path.relative_to(data_dir), raw_item)
            if model_cls is None:
                errors.append(f"{rel_label} (id={item_id}): cannot determine schema for record.")
                continue

            try:
                record = model_cls.model_validate(raw_item)
            except ValidationError as exc:
                summary = "; ".join(err["msg"] for err in exc.errors())
                errors.append(f"{rel_label} (id={item_id}): {summary}")
                continue

            if record.id in seen_ids:
                errors.append(
                    f"{rel_label} (id={record.id}): duplicate id (already seen in {seen_ids[record.id]})."
                )
            else:
                seen_ids[record.id] = rel_label

            category = record.category.value if hasattr(record.category, "value") else str(record.category)
            counts[model_cls.__name__][category] += 1

    return {model: dict(counter) for model, counter in sorted(counts.items())}, errors


def main(data_dir: Path = DEFAULT_DATA_DIR) -> int:
    counts, errors = validate_data(data_dir)

    print("Counts per category:")
    if not counts:
        print("  (none)")
    else:
        for model_name, category_counts in counts.items():
            for category, count in sorted(category_counts.items()):
                print(f"  {model_name} [{category}]: {count}")

    if errors:
        print(f"FAIL: {len(errors)} error(s) found:")
        for error in errors:
            print(f"  - {error}")
        return 1

    total = sum(sum(c.values()) for c in counts.values())
    print(f"PASS: validated {total} record(s) with unique ids.")
    return 0


if __name__ == "__main__":
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_DIR
    raise SystemExit(main(target_dir))
