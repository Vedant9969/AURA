# AURA Progress

## C0 — Ollama baseline benchmark

Run date: 2026-12-06

Hardware / OS: Windows (10.0.26300), 12th Gen Intel(R) Core(TM) i5-12450HX, 11.7 GiB RAM, NVIDIA GeForce RTX 2050 (4096 MiB VRAM, CUDA 13.2)

| Model | Average tokens/sec | Invalid outputs | Notes |
| --- | ---: | ---: | --- |
| qwen2.5:1.5b | 42.15 | 0 | 4 prompts; schema-valid JSON on all 4 |
| qwen2.5:3b | 28.51 | 0 | 4 prompts; schema-valid JSON on all 4 |

Raw CSV path: `eval/results/bench_20261206_212141.csv`

Tests (`python -m pytest backend/tests -v -rs`): 44 passed, 0 failed, 0 skipped in 8.53s (including `test_local_ollama_development_model`).

## C1 — Data schemas and test-case format

Run date:

Results:

Tests:

## C2 — State extractor

Run date: 2026-12-06

| Split | Model | Exact match | First-try valid JSON | Retry rate | Fallback rate | Avg input tokens | Avg latency (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | qwen2.5:1.5b | 12/20 (60.0%) | 100.0% | 0.0% | 0.0% | 630.1 | 0.797 |
| dev | qwen2.5:3b | 17/20 (85.0%) | 75.0% | 25.0% | 10.0% | 833.8 | 1.387 |
| dev | rule_based | 13/20 (65.0%) | N/A | N/A | 100.0% | 0.0 | 0.000 |
| heldout | qwen2.5:1.5b | 4/10 (40.0%) | 90.0% | 10.0% | 0.0% | 707.0 | 1.083 |
| heldout | qwen2.5:3b | 4/10 (40.0%) | 90.0% | 10.0% | 0.0% | 708.4 | 1.591 |
| heldout | rule_based | 7/10 (70.0%) | N/A | N/A | 100.0% | 0.0 | 0.000 |

Per-category exact-match accuracy:
- `dev` — `qwen2.5:1.5b`: `long_term=100%`, `temporary=25%`, `conflict=50%`, `goal_change=50%`, `none=33%`, `noisy=100%`
- `dev` — `qwen2.5:3b`: `long_term=60%`, `temporary=100%`, `conflict=75%`, `goal_change=100%`, `none=100%`, `noisy=100%`
- `dev` — `rule_based`: `long_term=80%`, `temporary=75%`, `conflict=25%`, `goal_change=0%`, `none=100%`, `noisy=100%`
- `heldout` — `qwen2.5:1.5b`: `long_term=67%`, `temporary=50%`, `conflict=50%`, `goal_change=0%`, `none=0%`, `noisy=0%`
- `heldout` — `qwen2.5:3b`: `long_term=67%`, `temporary=50%`, `conflict=0%`, `goal_change=0%`, `none=0%`, `noisy=100%`
- `heldout` — `rule_based`: `long_term=100%`, `temporary=100%`, `conflict=0%`, `goal_change=0%`, `none=100%`, `noisy=100%`

Raw CSV path: `eval/results/extractor_all_20261206_214003.csv`

Data validation (`python eval/validate_data.py`): `PASS: validated 37 record(s) with unique ids.`

Tests (`python -m pytest backend/tests -q -rs`): `60 passed in 11.75s` (0 failed, 0 skipped).

## Notes

