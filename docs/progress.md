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

## Notes

