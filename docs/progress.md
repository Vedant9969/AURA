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

## Notes

