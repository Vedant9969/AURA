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

## Notes

