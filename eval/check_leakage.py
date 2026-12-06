"""Dataset integrity, schema, routing, and cross-split leakage audit for AURA C10."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aura.agent.planner import DeterministicPlanner  # noqa: E402
from aura.schemas import (  # noqa: E402
    HistoryTurn,
    ResponseCheck,
    StateField,
    StateItem,
    TestCase,
    TestCaseCategory,
    ToolName,
)
from aura.tools.document_rag import DocumentRAGTool  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
FULL_DIR = DATA_DIR / "testcases" / "full"
PILOT_FILES = [
    DATA_DIR / "testcases" / "example_case.json",
    DATA_DIR / "testcases" / "pilot_dev.json",
    DATA_DIR / "testcases" / "pilot_heldout.json",
]
FULL_FILES = [
    FULL_DIR / "full_dev.json",
    FULL_DIR / "full_heldout.json",
]
SEQUENTIAL_FILE = DATA_DIR / "testcases" / "sequential" / "sequential_suite.json"

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "of",
        "to",
        "for",
        "with",
        "and",
        "or",
        "do",
        "does",
        "did",
        "what",
        "why",
        "how",
        "when",
        "where",
        "which",
        "explain",
        "me",
        "my",
        "i",
        "you",
        "your",
        "it",
        "this",
        "that",
        "from",
        "please",
        "can",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_cases_sha256(cases: list[TestCase]) -> str:
    canonical = json.dumps(
        [c.model_dump(mode="json") for c in sorted(cases, key=lambda x: x.id)],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_testcases_file(path: Path) -> list[TestCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]
    return [TestCase.model_validate(item) for item in items]


def validate_sequential_suite(path: Path) -> tuple[int, int, list[str]]:
    """Validate sequential_suite.json scenarios and nested turns without modifying core schemas."""
    errors: list[str] = []
    if not path.exists():
        return 0, 0, [f"Missing sequential suite: {path}"]

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return 0, 0, [f"Unreadable sequential suite {path}: {exc}"]

    if not isinstance(raw, list):
        return 0, 0, ["sequential_suite.json root must be a JSON array."]

    seen_ids: set[str] = set()
    total_turns = 0
    for idx, scen in enumerate(raw):
        if not isinstance(scen, dict):
            errors.append(f"Sequential item index {idx} is not an object.")
            continue
        sid = str(scen.get("id", "")).strip()
        if not sid:
            errors.append(f"Sequential item index {idx} missing non-empty id.")
            continue
        if sid in seen_ids:
            errors.append(f"Duplicate sequential scenario id: {sid}")
        seen_ids.add(sid)

        for key in ("title", "category", "turns"):
            if key not in scen:
                errors.append(f"{sid}: missing required key '{key}'.")

        try:
            for st in scen.get("initial_state", []):
                StateItem.model_validate(st)
        except ValidationError as exc:
            errors.append(f"{sid}: invalid initial_state: {exc.errors()[0]['msg']}")

        turns = scen.get("turns", [])
        if not isinstance(turns, list) or not (5 <= len(turns) <= 7):
            errors.append(f"{sid}: turns must contain 5 to 7 entries (found {len(turns) if isinstance(turns, list) else 'non-list'}).")
            continue

        total_turns += len(turns)
        planner = DeterministicPlanner(rag_tool=DocumentRAGTool())
        for t_idx, turn in enumerate(turns, start=1):
            if not isinstance(turn, dict):
                errors.append(f"{sid} turn {t_idx}: not an object.")
                continue
            if turn.get("turn_index") != t_idx:
                errors.append(f"{sid} turn {t_idx}: expected turn_index={t_idx}, got {turn.get('turn_index')}.")
            msg = str(turn.get("user_message", "")).strip()
            if not msg:
                errors.append(f"{sid} turn {t_idx}: empty user_message.")
            try:
                expected_tool = ToolName(str(turn.get("expected_tool", "")))
                actual_tool = planner.plan(msg, []).selected_tool
                if actual_tool != expected_tool:
                    errors.append(
                        f"{sid} turn {t_idx}: planner={actual_tool.value}, expected={expected_tool.value}."
                    )
            except ValueError:
                errors.append(f"{sid} turn {t_idx}: invalid expected_tool '{turn.get('expected_tool')}'.")
            try:
                for st in turn.get("expected_active_state", []):
                    StateItem.model_validate(st)
                for chk in turn.get("checks", []):
                    ResponseCheck.model_validate(chk)
                for fld in turn.get("expected_removed_fields", []):
                    StateField(fld)
            except (ValidationError, ValueError) as exc:
                errors.append(f"{sid} turn {t_idx}: schema error: {exc}")

    return len(raw), total_turns, errors


def run_audit(
    *,
    jaccard_threshold: float = 0.50,
    manifest_path: Path | None = None,
) -> tuple[bool, dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    all_ids: dict[str, str] = {}
    # 1. Collect extraction IDs to guarantee global ID uniqueness
    for ext_file in sorted((DATA_DIR / "extraction").glob("*.json")):
        payload = json.loads(ext_file.read_text(encoding="utf-8"))
        for row in payload:
            rid = str(row.get("id", ""))
            if rid in all_ids:
                errors.append(f"Duplicate id '{rid}' in {ext_file.name} and {all_ids[rid]}.")
            else:
                all_ids[rid] = ext_file.name

    # 2. Load pilot and full datasets
    loaded_groups: dict[str, list[TestCase]] = {}
    for path in [*PILOT_FILES, *FULL_FILES]:
        if not path.exists():
            errors.append(f"Missing dataset file: {path}")
            continue
        try:
            cases = _load_testcases_file(path)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            errors.append(f"Schema/load error in {path.name}: {exc}")
            continue
        loaded_groups[path.name] = cases
        for case in cases:
            if case.id in all_ids:
                errors.append(f"Duplicate id '{case.id}' in {path.name} and {all_ids[case.id]}.")
            else:
                all_ids[case.id] = path.name

            # Validate HistoryTurn cleanly (TestCase already validates, verify chronological/active flags)
            for item in case.expected_state:
                if not item.active:
                    errors.append(f"{case.id}: expected_state entry {item.field.value} has active=False.")

    # 3. Validate full_dev and full_heldout counts & split balance
    for fname, expected_split in (("full_dev.json", "dev"), ("full_heldout.json", "heldout")):
        cases = loaded_groups.get(fname, [])
        if len(cases) != 70:
            errors.append(f"{fname}: expected 70 cases, found {len(cases)}.")
        cats = Counter(c.category.value for c in cases)
        for cat in TestCaseCategory:
            if cats[cat.value] != 10:
                errors.append(f"{fname}: category '{cat.value}' has {cats[cat.value]} cases (expected 10).")
        wrong_splits = [c.id for c in cases if c.split.value != expected_split]
        if wrong_splits:
            errors.append(f"{fname}: cases with wrong split: {wrong_splits[:5]}")

    # 4. Exact duplicate queries across all TestCase files
    seen_queries: dict[str, str] = {}
    for fname, cases in loaded_groups.items():
        for case in cases:
            norm_q = " ".join(case.query.lower().split())
            if norm_q in seen_queries:
                errors.append(
                    f"Duplicate query between {case.id} ({fname}) and {seen_queries[norm_q]}."
                )
            else:
                seen_queries[norm_q] = f"{case.id} ({fname})"

    # 5. Cross-split similarity leakage check (dev/pilot vs full_heldout; full_dev vs full_heldout)
    full_dev = loaded_groups.get("full_dev.json", [])
    full_ho = loaded_groups.get("full_heldout.json", [])
    pilot_all = [
        *loaded_groups.get("example_case.json", []),
        *loaded_groups.get("pilot_dev.json", []),
        *loaded_groups.get("pilot_heldout.json", []),
    ]

    max_dev_ho_jaccard = 0.0
    max_pair = ("", "")
    for ho_case in full_ho:
        ho_tok = _content_tokens(ho_case.query)
        for other in [*full_dev, *pilot_all]:
            sim = _jaccard(ho_tok, _content_tokens(other.query))
            if sim > max_dev_ho_jaccard:
                max_dev_ho_jaccard = sim
                max_pair = (other.id, ho_case.id)
            if sim >= jaccard_threshold:
                errors.append(
                    f"High query similarity ({sim:.2f} >= {jaccard_threshold:.2f}) between "
                    f"{other.id} and {ho_case.id}: '{other.query}' vs '{ho_case.query}'."
                )

    # 6. Verify DeterministicPlanner expected_tool alignment across all cases
    planner = DeterministicPlanner(rag_tool=DocumentRAGTool())
    for fname, cases in loaded_groups.items():
        for case in cases:
            decision = planner.plan(case.query, [])
            if decision.selected_tool != case.expected_tool:
                errors.append(
                    f"Tool routing mismatch in {fname} {case.id}: planner={decision.selected_tool.value}, "
                    f"expected={case.expected_tool.value} for query='{case.query}'."
                )

    # 7. Sequential suite validation
    seq_count, seq_turns, seq_errors = validate_sequential_suite(SEQUENTIAL_FILE)
    errors.extend(seq_errors)
    if seq_count != 12:
        errors.append(f"sequential_suite.json: expected 12 scenarios, found {seq_count}.")

    # 8. Optional frozen manifest SHA-256 verification
    hashes: dict[str, dict[str, str]] = {}
    for path in [*FULL_FILES, SEQUENTIAL_FILE]:
        if path.exists():
            entry: dict[str, str] = {"file_sha256": file_sha256(path)}
            if path in FULL_FILES and path.name in loaded_groups:
                entry["canonical_sha256"] = canonical_cases_sha256(loaded_groups[path.name])
            hashes[path.relative_to(PROJECT_ROOT).as_posix()] = entry

    if manifest_path is not None:
        if not manifest_path.exists():
            errors.append(f"Manifest not found: {manifest_path}")
        else:
            manifest_text = manifest_path.read_text(encoding="utf-8")
            for rel_path, digest_map in hashes.items():
                if digest_map["file_sha256"] not in manifest_text:
                    errors.append(f"Frozen manifest missing/mismatched file SHA-256 for {rel_path}.")

    report = {
        "full_dev_count": len(full_dev),
        "full_heldout_count": len(full_ho),
        "pilot_count": len(pilot_all),
        "sequential_scenarios": seq_count,
        "sequential_turns": seq_turns,
        "max_cross_split_jaccard": round(max_dev_ho_jaccard, 4),
        "max_similarity_pair": max_pair,
        "hashes": hashes,
        "warnings": warnings,
        "errors": errors,
    }
    return len(errors) == 0, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit C10 datasets for schema & split leakage.")
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.50,
        help="Reject cross-split query content-token Jaccard >= threshold (default: 0.50).",
    )
    parser.add_argument(
        "--verify-manifest",
        type=Path,
        default=None,
        help="Optional markdown manifest file to verify frozen SHA-256 hashes against.",
    )
    args = parser.parse_args(argv)

    ok, report = run_audit(
        jaccard_threshold=args.jaccard_threshold,
        manifest_path=args.verify_manifest,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not ok:
        print(f"FAIL: {len(report['errors'])} leakage/validation issue(s) found.")
        return 1
    print("PASS: C10 datasets passed schema, routing, uniqueness, and leakage checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
