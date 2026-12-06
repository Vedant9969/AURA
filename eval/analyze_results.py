"""Statistical analysis, paired tests, confidence intervals, and Pareto summary for AURA CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def _percentile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 4)


def wilson_ci(successes: int, total: int, z: float = 1.95996398454) -> tuple[float, float] | None:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value over discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5**n)
    return round(min(1.0, 2.0 * tail), 6)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni step-down adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, cand)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Compute paired bootstrap 95% CI on mean difference."""
    n = len(diffs)
    if n == 0:
        return None
    if n == 1:
        val = round(diffs[0], 4)
        return val, val
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    lo_idx = int(0.025 * (n_boot - 1))
    hi_idx = int(0.975 * (n_boot - 1))
    return round(means[lo_idx], 4), round(means[hi_idx], 4)


def _as_bool(val: Any) -> bool:
    return str(val).strip().lower() in {"true", "1", "yes"}


def _load_case_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows.extend(reader)
    return rows


def analyze_case_rows(rows: list[dict[str, str]], *, n_boot: int = 2000) -> dict[str, Any]:
    """Compute system summaries, Pareto cost/accuracy metrics, and paired tests vs S5."""
    by_group: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row.get("split", "unknown"), row.get("model", "unknown"), row.get("system", "unknown"))
        by_group[key].append(row)

    summaries: list[dict[str, Any]] = []
    for (split_name, model_name, sys_name), items in sorted(by_group.items()):
        n = len(items)
        all_pass_cnt = sum(1 for r in items if _as_bool(r.get("all_checks_passed", False)))
        chk_p = sum(int(r["checks_passed"]) for r in items)
        chk_t = sum(int(r["checks_total"]) for r in items)
        state_vals = [int(r["final_state_match"]) for r in items if r.get("final_state_match", "") != ""]
        tool_vals = [int(r["tool_match"]) for r in items if r.get("tool_match", "") != ""]
        mem_vals = [
            float(r["memory_relevance_evaluated"])
            for r in items
            if r.get("memory_relevance_evaluated", "") != ""
        ]
        lats = sorted(float(r["e2e_latency_s"]) for r in items)
        avg_in_tok = round(sum(int(r["input_tokens"]) for r in items) / n, 1) if n else 0.0
        avg_out_tok = round(sum(int(r["output_tokens"]) for r in items) / n, 1) if n else 0.0
        all_pass_rate = round(all_pass_cnt / n, 4) if n else 0.0

        summaries.append(
            {
                "split": split_name,
                "model": model_name,
                "system": sys_name,
                "cases": n,
                "checks_passed": chk_p,
                "checks_total": chk_t,
                "check_pass_rate": round(chk_p / chk_t, 4) if chk_t else 0.0,
                "all_checks_passed": all_pass_cnt,
                "all_checks_case_rate": all_pass_rate,
                "all_checks_wilson_95ci": wilson_ci(all_pass_cnt, n),
                "state_applicable_cases": len(state_vals),
                "final_state_accuracy": round(sum(state_vals) / len(state_vals), 4) if state_vals else None,
                "memory_applicable_cases": len(mem_vals),
                "avg_memory_relevance": round(sum(mem_vals) / len(mem_vals), 4) if mem_vals else None,
                "tool_applicable_cases": len(tool_vals),
                "tool_match_rate": round(sum(tool_vals) / len(tool_vals), 4) if tool_vals else None,
                "avg_input_tokens": avg_in_tok,
                "avg_output_tokens": avg_out_tok,
                "avg_latency_s": round(sum(lats) / n, 4) if n else 0.0,
                "p50_latency_s": _percentile(lats, 50.0),
                "p95_latency_s": _percentile(lats, 95.0),
                "all_pass_per_1k_in_tokens": round((all_pass_rate / avg_in_tok) * 1000.0, 4) if avg_in_tok > 0 else None,
            }
        )

    # Paired comparisons against S5 within each (split, model)
    paired_comparisons: list[dict[str, Any]] = []
    by_split_model: dict[tuple[str, str], dict[str, dict[str, dict[str, str]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        sm = (row.get("split", "unknown"), row.get("model", "unknown"))
        by_split_model[sm][row["system"]][row["case_id"]] = row

    for (split_name, model_name), sys_map in sorted(by_split_model.items()):
        s5_cases = sys_map.get("S5")
        if not s5_cases:
            continue

        for family_name, family_members in (
            ("baselines", ("S1", "S2", "S3", "S4")),
            ("ablations", ("A1", "A2", "A3", "A4", "A5")),
        ):
            family_rows: list[dict[str, Any]] = []
            raw_pvals: list[float] = []
            for other_sys in family_members:
                other_cases = sys_map.get(other_sys)
                if not other_cases:
                    continue
                common_ids = sorted(set(s5_cases.keys()) & set(other_cases.keys()))
                if not common_ids:
                    continue

                b = 0  # S5 pass, other fail
                c = 0  # S5 fail, other pass
                acc_diffs: list[float] = []
                lat_diffs: list[float] = []
                for cid in common_ids:
                    s5_ok = _as_bool(s5_cases[cid]["all_checks_passed"])
                    oth_ok = _as_bool(other_cases[cid]["all_checks_passed"])
                    if s5_ok and not oth_ok:
                        b += 1
                    elif oth_ok and not s5_ok:
                        c += 1
                    acc_diffs.append(float(s5_ok) - float(oth_ok))
                    lat_diffs.append(
                        float(s5_cases[cid]["e2e_latency_s"]) - float(other_cases[cid]["e2e_latency_s"])
                    )

                p_raw = exact_mcnemar_pvalue(b, c)
                raw_pvals.append(p_raw)
                family_rows.append(
                    {
                        "split": split_name,
                        "model": model_name,
                        "family": family_name,
                        "reference": "S5",
                        "comparison": other_sys,
                        "paired_n": len(common_ids),
                        "s5_only_pass_b": b,
                        "other_only_pass_c": c,
                        "mean_all_pass_delta": round(sum(acc_diffs) / len(common_ids), 4),
                        "all_pass_delta_boot_95ci": paired_bootstrap_ci(acc_diffs, n_boot=n_boot),
                        "mean_latency_delta_s": round(sum(lat_diffs) / len(common_ids), 4),
                        "latency_delta_boot_95ci": paired_bootstrap_ci(lat_diffs, n_boot=n_boot),
                        "mcnemar_p_raw": p_raw,
                    }
                )

            adjusted = holm_bonferroni(raw_pvals)
            for row, p_adj in zip(family_rows, adjusted):
                row["mcnemar_p_holm"] = p_adj
                row["statistically_significant"] = p_adj < 0.05
                row["interpretation"] = (
                    "statistically_significant_at_alpha_0.05"
                    if p_adj < 0.05
                    else "descriptive_only_not_significant"
                )
            paired_comparisons.extend(family_rows)

    return {
        "summaries": summaries,
        "paired_comparisons": paired_comparisons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze AURA evaluation case CSVs.")
    parser.add_argument(
        "--cases-csv",
        nargs="+",
        type=Path,
        required=True,
        help="One or more baselines_cases_*.csv files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("eval/results"),
        help="Output directory for JSON/CSV analysis files.",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args(argv)

    rows = _load_case_rows(args.cases_csv)
    if not rows:
        print("FAIL: no case rows found in input CSV(s).")
        return 1

    analysis = analyze_case_rows(rows, n_boot=args.bootstrap_resamples)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = args.out_dir / f"analysis_summary_{stamp}.json"
    paired_csv = args.out_dir / f"analysis_paired_{stamp}.csv"

    json_path.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    if analysis["paired_comparisons"]:
        with paired_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(analysis["paired_comparisons"][0].keys()))
            writer.writeheader()
            writer.writerows(analysis["paired_comparisons"])

    print(f"Analysis JSON: {json_path}")
    if analysis["paired_comparisons"]:
        print(f"Paired CSV: {paired_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
