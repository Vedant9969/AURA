# AURA C10 Dataset Manifest (`c10-v1.0`)

Created: 2026-12-07
Dataset Version: `c10-v1.0`
Heldout Freeze Status: **READY FOR GIT FREEZE — DO NOT INSPECT OR TUNE ON `full_heldout.json`**

## 1. File Inventory & Frozen SHA-256 Checksums

| File | Records / Turns | File SHA-256 | Canonical Content SHA-256 |
| --- | --- | --- | --- |
| `data/testcases/full/full_dev.json` | 70 `TestCase` (`dev`) | `a30521a6005d99ab8123822a01931c1f2b1cc0d6aefc741fabd0f61e398a30a7` | `8be099bf4a189367f98aff4c320addb8c149c0a8d3b4117b36f1a341a66d6674` |
| `data/testcases/full/full_heldout.json` | 70 `TestCase` (`heldout`, **FROZEN**) | `a9aece2203bd8b25e588c3c8f2ffabd3f1da49b064b124e8413b273d46cde124` | `0b53e431071c378b815b7369fd44ff793dd8c4ab99bdaed9adfbc76126bdd7e5` |
| `data/testcases/sequential/sequential_suite.json` | 12 scenarios / 61 turns | `bbecbbf90dc9e3c6624600519660b53345b8043fd4e67414fd2ec5e51c4bec1a` | — |
| `data/docs/algorithms_notes.md` | Reference doc (`dev` & `heldout` disjoint sections) | `3e22c47aee95664c5937b25746470460dc1ccf20bf515ac4131c9cba3ddc2059` | — |
| `data/docs/networking_notes.md` | Reference doc (`dev` & `heldout` disjoint sections) | `69e4769c0c9a202f6a7f016d929f275fa759fdc5f260bffd65ed5a4dd9d5a19e` | — |

*Preserved Untouched C7 Pilot Artifacts:*
- `data/testcases/example_case.json` (`1` dev)
- `data/testcases/pilot_dev.json` (`14` dev)
- `data/testcases/pilot_heldout.json` (`14` heldout)
- All existing CSV files in `eval/results/`

## 2. Category, Tool & Applicable Denominator Breakdown

| Split | Total Cases | Categories (`10` each × `7`) | Expected Tool Distribution | State-Applicable Cases (`initial_state` or `expected_state` non-empty) | Memory-Relevance-Applicable Cases (active `expected_state` non-empty) |
| --- | ---: | --- | --- | ---: | ---: |
| `full_dev` | 70 | `profile_recall`: 10, `latest_preference`: 10, `preference_evolution`: 10, `conflict_resolution`: 10, `goal_change`: 10, `tool_selection`: 10, `noisy_history`: 10 | `direct_answer`: 62, `calculator`: 4, `document_rag`: 4 | **64 / 70** (`6` stateless tool/hard-negative cases are `N/A`, never auto-pass) | **60 / 70** (`10` stateless/revoke cases with empty active `expected_state` are `N/A`) |
| `full_heldout` | 70 | `profile_recall`: 10, `latest_preference`: 10, `preference_evolution`: 10, `conflict_resolution`: 10, `goal_change`: 10, `tool_selection`: 10, `noisy_history`: 10 | `direct_answer`: 62, `calculator`: 4, `document_rag`: 4 | **64 / 70** (`6` stateless tool/hard-negative cases are `N/A`, never auto-pass) | **60 / 70** (`10` stateless/revoke cases with empty active `expected_state` are `N/A`) |

## 3. Methodological Rules Enforced in C10

1. **A1 (`no_persistence`) Isolation:** `A1` must strictly disable seeding/loading prior cross-turn persistent state (`initial_state`) while leaving current-turn extraction, current-turn conflict resolution, retrieval over current-turn extracted state, planner, and tools intact.
2. **State Correctness Denominator (`64/70`):** Cases without any `initial_state` and without any `expected_state` (`tool_selection` stateless calculator/RAG/hard-negative cases) must be marked `N/A` for final effective-state correctness rather than counted as auto-correct. Explicit `revoke` cases (`initial_state` non-empty -> `expected_state=[]`) remain applicable (`4` per split).
3. **S1/S2 Structural Absence vs. Retrieval Failure:** In reporting and CSV analysis, `S1`/`S2` structural `memory_relevance` (`0.0` by protocol definition because S1/S2 have no memory retrieval module) must be distinguished explicitly from retrieval failures on memory-enabled systems (`S3`, `S4`, `S5`, `A1`–`A4`).

## 4. Verification Command

Verify dataset integrity, leakage bounds (`max_cross_split_jaccard = 0.2727 < 0.50`), routing alignment, and frozen SHA-256 hashes at any time before evaluation:

```powershell
python eval/check_leakage.py --verify-manifest docs/c10_dataset_manifest.md
```
