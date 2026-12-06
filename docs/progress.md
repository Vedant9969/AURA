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

## C3 — State Manager + PostgreSQL

Run date: 2026-12-06

### Architecture
- **Database layer** (`backend/aura/db/database.py`, `backend/aura/db/schema.sql`): `Database` connection/transaction manager using `psycopg[binary]` (3.3.5), `ensure_database_exists`, `init_db`, and credential redaction (`redact_database_url`).
- **Repository layer** (`backend/aura/db/repository.py`): `StateRepository` with typed `StoredStateItem` and `StateHistoryEntry` models, transactional `SELECT ... FOR UPDATE` updates, and immutable `JSONB` snapshots on every create/update/deactivation.
- **Service layer** (`backend/aura/services/state_manager.py`): `StateManager` validating inputs against Module 2 `StateItem` schemas without conflict resolution.

### Database Schema (`aura` and `aura_test`)
- `state_items`: `id` (BIGSERIAL PK), `user_id`, `field`, `value`, `confidence` (`0.0`–`1.0`), `source` (`explicit|inferred|feedback`), `timestamp` (`TIMESTAMPTZ`), `scope` (`long_term|temporary`), `priority`, `active`, `created_at`, `updated_at`; indexed on `(user_id, active)` and `(user_id, field, scope)`.
- `state_history`: `id` (BIGSERIAL PK), `state_item_id` (FK -> `state_items(id)` `ON DELETE CASCADE`), `user_id`, `version`, `action` (`created|updated|deactivated`), `previous_state` (`JSONB`), `new_state` (`JSONB`), `changed_at` (`TIMESTAMPTZ`); unique constraint `uq_state_history_item_version (state_item_id, version)`; indexed on `(user_id, changed_at DESC)`.

### Repository and Service Methods
- `StateRepository`: `create_item`, `get_items`, `get_item`, `update_item`, `deactivate_item`, `get_history`.
- `StateManager`: `add_state`, `get_state`, `get_state_item`, `update_state`, `deactivate_state`, `get_history`.

### PostgreSQL & Environment Configuration
- PostgreSQL 17.11 (`postgresql-x64-17` on `localhost:5432`), `psycopg[binary]` added to `requirements.txt`.
- Reads `DATABASE_URL` and `TEST_DATABASE_URL` from environment variables / `.env` (`.env` is gitignored; credentials are redacted in logs and error messages).
- Development DB (`aura`) and isolated test DB (`aura_test`) created and initialized idempotently without dropping `aura`.

### Verification Results
- `python -m pytest backend/tests/test_state_manager.py -v -rs`: `8 passed in 5.05s` (real PostgreSQL `aura_test` tests covering connection, initialization, CRUD, scopes, confidence/priority, history preservation, invalid data, connection error redaction, and transaction rollback).
- `python -m pytest backend/tests -m "not integration" -q -rs`: `66 passed, 2 deselected in 5.84s`.
- `python -m pytest backend/tests -q -rs`: `68 passed in 16.43s` (0 failed, 0 skipped).
- `python eval/validate_data.py`: `PASS: validated 37 record(s) with unique ids.`

### Remaining Limitations
- Module 5 conflict resolution (superseding conflicting active preferences, temporary override expiry, and revocation rules) is intentionally not implemented yet.
- Connection pooling, FastAPI endpoints, and LangGraph orchestration remain deferred to later modules.

## C4 — Conflict Resolver

Run date: 2026-12-06

### Implementation
- **Conflict resolver service** (`backend/aura/services/conflict_resolver.py`): `ConflictResolver`, `ResolutionOutcome` (`accept_new`, `update_existing`, `keep_existing`, `temporary_override`, `revoke_existing`), and `ResolutionResult` (`outcome`, `field`, `decision`, `explanation`, `active_item`, `previous_item`, `expired_items`, `affected_items`).
- **Expiration support** (`backend/aura/db/schema.sql`, `backend/aura/db/repository.py`, `backend/aura/services/state_manager.py`): Added nullable `expires_at TIMESTAMPTZ` column on `state_items` (idempotent `ADD COLUMN IF NOT EXISTS`) and optional `expires_at` parameter on `StateRepository` / `StateManager` without altering Module 2 `StateItem`.

### Deterministic Resolution Rules
1. **Repeated value**: Same value in active same-scope state -> `keep_existing` (`same_value_repeated`).
2. **Stale timestamp**: Incoming `timestamp < existing.timestamp` -> `keep_existing` (`older_timestamp_rejected`).
3. **Source authority**: `inferred` cannot overwrite active `explicit`/`feedback` (`inferred_cannot_override_explicit`); `explicit`/`feedback` supersedes active `inferred` (`explicit_supersedes_inferred`).
4. **Priority & recency (same source tier)**: Lower incoming `priority` -> `keep_existing` (`lower_priority_rejected`); equal/higher `priority` -> `update_existing` (`higher_priority_wins` / `newer_same_tier_wins`), preserving prior snapshot in `state_history`.
5. **Temporary overrides & expiration**: Temporary preferences create/update in `temporary` scope (`temporary_override`) while leaving `long_term` items `active=True`. `expire_temporary_states` (invoked automatically during resolution and `get_effective_state`) deactivates items with `expires_at <= at_time` via `StateManager.deactivate_state`, restoring the preserved `long_term` state.
6. **Revocation**: `revoke_state` (or `OperationType.revoke`) deactivates matching active items (recording `deactivated` in `state_history`); revoking a `temporary` override restores the preserved `long_term` item.

### Example Conflict Scenarios
- **Temporary override + expiry**: Active `long_term` `answer_length="concise"` + temporary `answer_length="detailed"` (`expires_at=t+30m`) -> `temporary_override`; at `t+15m` effective state is `detailed`; at `t+31m` temporary item is deactivated in `state_history` and `concise` becomes effective again.
- **Explicit vs inferred**: Active `inferred` `knowledge_level="beginner"` (`priority=5`) + `explicit` `knowledge_level="advanced"` (`priority=1`) -> `update_existing` (`explicit_supersedes_inferred`). Reverse direction (`inferred` arriving after `explicit`) -> `keep_existing`.
- **Priority / timestamp guard**: Active `example_style="code"` (`priority=10`) + incoming `"theoretical"` (`priority=2`) -> `keep_existing`; older `timestamp` arriving after newer `timestamp` -> `keep_existing`.

### Verification Results
- `python -m pytest backend/tests/test_conflict_resolver.py -v -rs`: `13 passed in 8.02s` (real PostgreSQL `aura_test` covering all 13 scenarios).
- `python -m pytest backend/tests -q -rs`: `81 passed in 24.18s` (0 failed, 0 skipped).
- `python eval/validate_data.py`: `PASS: validated 37 record(s) with unique ids.`

### Remaining Limitations & Unresolved Policy Decisions
- **Extractor `override_once` duration**: Module 3 emits `override_once` (`scope="temporary"`) without a timestamp expiry; single-turn expiry after response delivery requires turn lifecycle tracking in Module 6 (LangGraph pipeline).
- **Same-tier confidence tie-breaking**: When `source`, `priority`, and `timestamp` are all equal and values differ, recency wins (`newer_same_tier_wins`) rather than comparing `confidence`; confidence-based tie-breaking can be added if needed.
- **Unscoped `revoke` when both scopes exist**: Revoking a field with `scope=None` deactivates all active items for that field; callers wanting to revert only a temporary override should pass `scope=Scope.temporary`.

## C5 — Core Agent Pipeline

Run date: 2026-12-06

### Pipeline Architecture & LangGraph Nodes
Implemented a 9-node modular `langgraph` (`>=1.2,<2.0`) `StateGraph` (`backend/aura/agent/pipeline.py`) exposed via `AURASystem.answer(user_id, message)` (`backend/aura/agent/system.py`):
1. `input_processing`: validates `user_id`, `message`, and optional conversation `history`, initializing `AgentGraphState`.
2. `state_extraction`: loads active state via `ConflictResolver` and invokes Module 3 `StateExtractor.extract`.
3. `state_update`: applies extracted `StateOperation`s through Module 5 `ConflictResolver` and Module 4 `StateManager`, tracking any turn-local `override_once` item IDs.
4. `memory_retrieval` (`backend/aura/agent/memory.py`): deterministic relevance filtering over effective state (`language`, `answer_length`, `urgency` always included when active; `knowledge_level`/`example_style` for explanations or non-numeric queries; `current_goal` only when query tokens or goal cues match).
5. `planner` (`backend/aura/agent/planner.py`): deterministic `DeterministicPlanner` producing `PlanDecision` (`user_intent`, `requires_memory`, `requires_tool`, `selected_tool`, `response_style`, `rationale`).
6. `tool_selection`: deterministic `select_tool` validation/routing to `calculator`, `document_rag`, or `direct_answer`.
7. `tool_execution` (`backend/aura/tools/executor.py`): runs `ToolExecutor`, returning structured `ToolResult` on success/failure and rejecting unsupported tools.
8. `response_generation`: prompts local Qwen2.5 via `OllamaClient.chat` (`backend/aura/prompts/responder.txt`, `config.py` `GENERATION_OPTIONS`) with safe preference summaries, plan, and tool output; enforces non-empty response and cleans up turn-local `override_once` items afterward.
9. `execution_logging`: emits structured `ExecutionLog` (redacting DB credentials/secrets).

### State Transitions & Tools
- State flow: `START -> input_processing -> state_extraction -> state_update -> memory_retrieval -> planner -> tool_selection -> tool_execution -> response_generation -> execution_logging -> END`.
- **Calculator** (`backend/aura/tools/calculator.py`): AST-based safe evaluator supporting arithmetic ops, `% of`, and math functions (`sqrt`, `abs`, `round`, `pow`, etc.), blocking unsafe constructs and division by zero.
- **Document RAG** (`backend/aura/tools/document_rag.py`): local chunked TF-IDF/lexical retriever over `data/docs/` (handles empty `data/docs/` gracefully without errors).
- **Direct Answer**: bypasses external tool execution when no calculation or document lookup is required.

### Ollama & Database Integration
- Reuses `OllamaClient` (`qwen2.5:1.5b` / `qwen2.5:3b`) for extraction and response generation with `config.py` options.
- Reuses PostgreSQL `Database`, `StateManager`, and `ConflictResolver` (`aura` for runtime/CLI; isolated `aura_test` for tests).

### Terminal Demo
Run from `D:\MAIN_AURA`:
```powershell
$env:PYTHONPATH = "backend"
python -m aura.cli --user-id demo_user
```
Supports multi-turn input with persistent `user_id`, prints response + `[memory]`, `[planner]`, `[tool]`, and `[latency]` debug metadata, and exits on `/exit` or `quit`.

### Verification Results
- `python -m pytest backend/tests/test_pipeline.py -v -rs`: `15 passed in 33.66s` (mocked-LLM unit + `aura_test` integration tests plus real local Ollama + PostgreSQL e2e runs on `qwen2.5:1.5b` and `qwen2.5:3b`).
- `python -m pytest backend/tests -m "not integration" -q -rs`: `92 passed, 4 deselected in 21.59s`.
- `python -m pytest backend/tests -q -rs`: `96 passed in 48.59s` (0 failed, 0 skipped).
- `python eval/validate_data.py`: `PASS: validated 37 record(s) with unique ids.`

### Known Limitations
- `data/docs/` currently contains `.gitkeep` only (no corpus files indexed yet; `document_rag` returns an empty-corpus note until `.md`/`.txt` files are added).
- Planner and tool selector are deterministic rule-based components; multi-step chained tool calls and Module 7 comparison configurations (`S1`–`S5`) are deferred to later modules.
- No FastAPI endpoints or React UI yet.

## C6 — Baseline Systems (S1–S5)

Run date: 2026-12-06

### Architecture Implemented
- **Shared baseline contract** (`backend/aura/baselines/base.py`, `backend/aura/prompts/baseline.txt`): `SystemId` (`S1`–`S5`), `BaselineSystem`, and `BaselineResult` recording `response`, `retrieved_memory`, `selected_tool`, actual `input_tokens`/`output_tokens`, `latency_seconds`, `model_used`, and `metadata` (including `generation_latency_seconds` and, for `S5`, `extraction_latency_seconds`).
- **Five isolated configurations** (`backend/aura/baselines/systems.py`, factory `create_baseline_system`):
  - `S1NoMemorySystem`: current query only; ignores `history` and `initial_state`.
  - `S2ChatHistorySystem`: current query + conversation `history`; ignores `initial_state`.
  - `S3RagMemorySystem`: lexical TF-IDF retrieval over an isolated per-user store seeded from `initial_state` and `history` user turns; no structured state extraction, conflict resolution, or tools.
  - `S4StaticProfileSystem`: always uses the fixed `static_profile` supplied at initialization when non-empty (falling back to `initial_state` only when no static profile was configured); no dynamic updates or tools.
  - `S5AuraSystem`: wraps C0–C5 `AURASystem` and requires explicit `aura_system`, `database`, or `use_test_db=True` so it cannot accidentally touch the development `aura` database.
- **Token & latency observability** (`backend/aura/agent/state.py`, `backend/aura/agent/pipeline.py`): added backwards-compatible `input_tokens`, `output_tokens`, `extraction_input_tokens`, `extraction_output_tokens`, `generation_input_tokens`, `generation_output_tokens`, `extraction_latency_seconds`, and `generation_latency_seconds` to `ExecutionLog` using actual Ollama measurements only.
- **Controlled evaluation methodology** (`eval/eval_baselines.py`):
  - Evaluates `--split dev|heldout|all` (default `dev`), isolating `S5` to `aura_test` with per-case cleanup.
  - Performs one untimed warm-up request (`"Reply with ok."`) per model via `warmup_model()` before timing `S1`–`S5`; warm-up tokens and latency are excluded from all totals.
  - Records `run_timestamp`, `split`, `model`, `system`, `temperature`, `seed`, and `num_ctx` in every CSV row.
  - `CheckType.language` uses a lightweight Unicode script heuristic (Devanagari for `Hindi`; Latin or ASCII numeric-only responses such as `"372"` without Devanagari for `English`), not full NLP language detection.
  - `score_memory_relevance` for `S3` requires both expected `field` and `value` tokens in the same retrieved snippet to prevent false positives on generic words; `tool_match_rate` is `N/A` for `S1`–`S4` (no tool execution).

### Test Commands & Results
- `python -m pytest backend/tests -m "not integration" -q -rs`: `101 passed, 5 deselected in 23.89s`.
- `python -m pytest backend/tests -q -rs`: `106 passed in 54.14s` (0 failed, 0 skipped).
- `python eval/validate_data.py`: `PASS: validated 37 record(s) with unique ids.`

### Illustrative Baseline Run (`python eval/eval_baselines.py --split dev`)
> **Dataset caveat**: Only **1** `dev` `TestCase` (`tc_001`) currently exists in `data/testcases/` (`heldout` has 0 cases). These numbers verify end-to-end execution and are **not** statistically meaningful.

Raw CSV path: `eval/results/baselines_dev_20261206_235414.csv`

| Model | System | Checks | Mem Rel | Tool Acc | In Tok (Ext / Gen) | Out Tok (Ext / Gen) | E2E Lat (s) | Gen Lat (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5:1.5b | S1 | 5/5 (100.0%) | 0.0000 | N/A | 77.0 | 16.0 | 0.226 | 0.226 |
| qwen2.5:1.5b | S2 | 5/5 (100.0%) | 0.0000 | N/A | 110.0 | 16.0 | 0.211 | 0.211 |
| qwen2.5:1.5b | S3 | 4/5 (80.0%) | 0.0000 | N/A | 77.0 | 85.0 | 1.025 | 1.025 |
| qwen2.5:1.5b | S4 | 4/5 (80.0%) | 0.6667 | N/A | 124.0 | 85.0 | 1.016 | 1.016 |
| qwen2.5:1.5b | S5 | 5/5 (100.0%) | 0.6667 | 100.0% | 930.0 (663.0 / 267.0) | 48.0 (32.0 / 16.0) | 1.298 | 0.264 |
| qwen2.5:3b | S1 | 4/5 (80.0%) | 0.0000 | N/A | 77.0 | 98.0 | 2.019 | 2.019 |
| qwen2.5:3b | S2 | 5/5 (100.0%) | 0.0000 | N/A | 110.0 | 16.0 | 0.360 | 0.360 |
| qwen2.5:3b | S3 | 5/5 (100.0%) | 0.0000 | N/A | 77.0 | 66.0 | 1.392 | 1.393 |
| qwen2.5:3b | S4 | 5/5 (100.0%) | 0.6667 | N/A | 124.0 | 16.0 | 0.361 | 0.361 |
| qwen2.5:3b | S5 | 5/5 (100.0%) | 0.6667 | 100.0% | 930.0 (663.0 / 267.0) | 30.0 (26.0 / 4.0) | 1.281 | 0.209 |

### Limitations
- Only 1 `TestCase` exists under `data/testcases/` (`example_case.json`); full comparative claims await the multi-case `dev` and `heldout` TestCase sets.
- `S3` uses lexical TF-IDF retrieval rather than dense embeddings, so queries with zero lexical overlap with memory text return no RAG hits (`0.0000` on `tc_001`).
- `CheckType.language` uses a Unicode script heuristic (Devanagari vs Latin/ASCII numeric) rather than full NLP language detection.

## C7 — Pilot Experiments and Evaluation

Run date: 2026-12-07

### Dataset & Runner Changes
- **Pilot dataset (29 total `TestCase`s)**: Kept [tc_001](file:///d:/MAIN_AURA/data/testcases/example_case.json) unchanged (`dev`) and added [pilot_dev.json](file:///d:/MAIN_AURA/data/testcases/pilot_dev.json) (`tc_dev_01`–`tc_dev_14`, `dev`, `dataset_sha256=e8e09a659ae8a7b6`) and [pilot_heldout.json](file:///d:/MAIN_AURA/data/testcases/pilot_heldout.json) (`tc_ho_01`–`tc_ho_14`, `heldout`, `dataset_sha256=d8da9839154f0edf`), balanced at 2 new cases per `TestCaseCategory` per split.
- **Grounded RAG docs**: Added `data/docs/aura_architecture.md` and `data/docs/cs_study_notes.md` for `document_rag` tool cases (verified zero false routing on unrelated `direct_answer` queries).
- **Generation stability guard**: Added `num_predict=384` to `GENERATION_OPTIONS` (`backend/aura/config.py`) and `timeout=60.0` to `OllamaClient` (`backend/aura/llm/ollama_client.py`) to prevent `temperature=0` runaway repetition loops on `1.5B`.
- **Reproducible reporting (`eval/eval_baselines.py`)**: Exports overall (`baselines_*.csv`), per-category (`baselines_by_category_*.csv`), and per-case (`baselines_cases_*.csv`) CSVs with `run_timestamp`, `git_commit`, `dataset_sha256`, `temperature=0`, `seed=42`, `num_ctx=4096`, and `warmup_enabled=True`.

### Verification Results
- `python eval/validate_data.py`: `PASS: validated 65 record(s) with unique ids.` (36 `ExtractionExample` + 29 `TestCase`).
- `python -m pytest backend/tests -m "not integration" -q -rs`: `102 passed, 5 deselected in 23.67s`.
- `python -m pytest backend/tests -q -rs`: `107 passed in 60.01s` (0 failed, 0 skipped).
- Development `aura` DB check: `aura_dev_rows=0` (untouched; all `S5` evaluation runs used `aura_test`).

### Pilot Evaluation Results (`dev`: 15 cases, `heldout`: 14 cases)
> **Dataset caveat**: 29 cases is a pilot study for directional comparison and failure analysis, **not** statistically significant proof. `heldout` was frozen prior to running and never used for tuning.

**Dev Split** (`eval/results/baselines_dev_20261207_010555.csv`, `baselines_by_category_dev_20261207_010555.csv`, `baselines_cases_dev_20261207_010555.csv`):

| Model | System | Checks | All-Pass | Mem Rel | Tool Acc | In Tok (Ext / Gen) | Out Tok | E2E Lat (s) | Gen Lat (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5:1.5b | S1 | 41/50 (82.0%) | 53.3% | 0.0000 | N/A | 77.4 | 228.2 | 2.689 | 2.689 |
| qwen2.5:1.5b | S2 | 40/50 (80.0%) | 46.7% | 0.0000 | N/A | 91.5 | 202.3 | 2.389 | 2.389 |
| qwen2.5:1.5b | S3 | 36/50 (72.0%) | 26.7% | 0.0357 | N/A | 87.0 | 196.1 | 2.312 | 2.312 |
| qwen2.5:1.5b | S4 | 45/50 (90.0%) | 66.7% | 0.4762 | N/A | 110.1 | 176.7 | 2.094 | 2.094 |
| qwen2.5:1.5b | S5 | 48/50 (96.0%) | 86.7% | 0.9405 | 100.0% | 904.9 (648.3 / 256.5) | 214.3 | 3.002 | 2.106 |
| qwen2.5:3b | S1 | 43/50 (86.0%) | 60.0% | 0.0000 | N/A | 77.4 | 206.1 | 4.199 | 4.199 |
| qwen2.5:3b | S2 | 45/50 (90.0%) | 73.3% | 0.0000 | N/A | 91.5 | 183.1 | 3.722 | 3.722 |
| qwen2.5:3b | S3 | 44/50 (88.0%) | 66.7% | 0.0357 | N/A | 87.0 | 183.4 | 3.740 | 3.740 |
| qwen2.5:3b | S4 | 45/50 (90.0%) | 73.3% | 0.4762 | N/A | 110.1 | 140.3 | 2.861 | 2.861 |
| qwen2.5:3b | S5 | 48/50 (96.0%) | 86.7% | 0.8690 | 100.0% | 1207.2 (963.5 / 243.7) | 209.5 | 4.853 | 3.001 |

**Heldout Split** (`eval/results/baselines_heldout_20261207_011355.csv`, `baselines_by_category_heldout_20261207_011355.csv`, `baselines_cases_heldout_20261207_011355.csv`):

| Model | System | Checks | All-Pass | Mem Rel | Tool Acc | In Tok (Ext / Gen) | Out Tok | E2E Lat (s) | Gen Lat (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5:1.5b | S1 | 34/39 (87.2%) | 71.4% | 0.0000 | N/A | 76.2 | 208.5 | 2.485 | 2.485 |
| qwen2.5:1.5b | S2 | 31/39 (79.5%) | 57.1% | 0.0000 | N/A | 90.9 | 223.5 | 2.626 | 2.626 |
| qwen2.5:1.5b | S3 | 34/39 (87.2%) | 64.3% | 0.0385 | N/A | 84.6 | 191.4 | 2.248 | 2.248 |
| qwen2.5:1.5b | S4 | 33/39 (84.6%) | 57.1% | 0.4615 | N/A | 109.4 | 128.7 | 1.523 | 1.523 |
| qwen2.5:1.5b | S5 | 34/39 (87.2%) | 71.4% | 0.9231 | 100.0% | 1008.4 (756.1 / 252.2) | 234.9 | 3.181 | 2.338 |
| qwen2.5:3b | S1 | 32/39 (82.0%) | 57.1% | 0.0000 | N/A | 76.2 | 195.7 | 4.012 | 4.012 |
| qwen2.5:3b | S2 | 31/39 (79.5%) | 57.1% | 0.0000 | N/A | 90.9 | 242.0 | 4.911 | 4.911 |
| qwen2.5:3b | S3 | 33/39 (84.6%) | 64.3% | 0.0385 | N/A | 84.6 | 164.3 | 3.351 | 3.351 |
| qwen2.5:3b | S4 | 36/39 (92.3%) | 85.7% | 0.4615 | N/A | 109.4 | 110.5 | 2.275 | 2.275 |
| qwen2.5:3b | S5 | 33/39 (84.6%) | 78.6% | 0.8462 | 100.0% | 1004.9 (758.2 / 246.7) | 232.1 | 5.278 | 3.934 |

### Observations & Limitations
- **Memory & tool accuracy**: On both `dev` and `heldout`, `S5` achieved `100.0%` tool selection accuracy and `0.8462`–`0.9405` memory relevance (vs `0.0357`–`0.0385` for lexical `S3` RAG and `0.4615`–`0.4762` for static `S4`).
- **Heldout check pass rate**: On `heldout`, `S5` (`87.2%` on `1.5b`, `84.6%` on `3b`) trailed `S4` on `3b` (`92.3%`) in raw surface check pass rate due to `S5` verbosity (`232.1` avg output tokens vs `S4`'s `110.5`) and small-model extraction/instruction adherence errors—showing the real cost/accuracy trade-off rather than uniform superiority.
- **Token overhead**: `S5` uses ~9–11× more input tokens per turn than `S1`–`S4` due to the structured extraction pass (`~648`–`963` extraction input tokens).

## C8 — FastAPI Backend

Implemented a local-development FastAPI layer around the existing `AURASystem` core without modifying C0–C7 behavior, datasets, or prompts.

### Implemented Endpoints & Modules
- **Modules**: `backend/aura/api/schemas.py`, `backend/aura/api/errors.py`, `backend/aura/api/routes.py`, `backend/aura/api/app.py`, `backend/aura/api/__init__.py`, plus CORS/input-bound settings in `backend/aura/config.py` and FastAPI/Uvicorn pins in `requirements.txt`.
- **Endpoints**:
  - `GET /health` — Checks PostgreSQL and local Ollama HTTP `/api/tags` readiness (`200 ok` or `503 degraded`).
  - `POST /chat` — Validates `ChatRequest` (`user_id`, `message`, bounded `history`, optional `model`), serializes shared `AURASystem.answer()` execution with `threading.Lock()` (`app.state.agent_lock`), and returns `ChatResponse` with `request_id`, tool status, planner decision, retrieved memory, token breakdown, and latency.
  - `GET /state/{user_id}` — Returns effective user state (`ConflictResolver.get_effective_state`) and stored state items (`active_only` filter).
  - `GET /state/{user_id}/history` — Returns chronological `state_history` mutation entries.
  - `DELETE /state/{user_id}/{field}` — Revokes active state for `field` (optional `scope` query parameter) via `ConflictResolver.revoke_state`.
- **Safety & Middleware**: `CORSMiddleware` configured via `CORS_ORIGINS`, `X-Request-ID` tracing middleware, and centralized exception handlers sanitizing PostgreSQL credentials without exposing stack traces.

### Running Locally
```powershell
$env:PYTHONPATH = "backend"
uvicorn aura.api.app:app --host 127.0.0.1 --port 8000
```
- Swagger / OpenAPI UI is served at `http://127.0.0.1:8000/docs`.

### Verification Results & Limitations
- `python -m pytest backend/tests/test_api.py -v -rs`: `10 passed, 1 warning in 20.76s` (unit, `aura_test` DB endpoint/CRUD, CORS, `agent_lock` concurrency serialization, and live Ollama `@pytest.mark.integration` test).
- `python -m pytest backend/tests -m "not integration" -q -rs`: `111 passed, 6 deselected, 1 warning in 27.93s`.
- `python -m pytest backend/tests -q -rs`: `117 passed, 1 warning in 61.24s`.
- `python eval/validate_data.py`: `PASS: validated 65 record(s) with unique ids.`
- `aura` development DB remained untouched (`aura_dev_rows=0`); `test_api.py` isolates test state by `user_id` against `aura_test`.
- **Limitations**: Intended for local development only (no public authentication/rate limiting); `POST /chat` serializes `AURASystem.answer()` calls via `threading.Lock()` to keep shared `OllamaClient.last_response` tracking safe on a single local Ollama server.

## Notes

