"""Integration and error-handling tests for Module 4 (PostgreSQL + StateManager)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from aura.db import (
    Database,
    DatabaseConnectionError,
    StateNotFoundError,
    StateRepository,
    ensure_database_exists,
    redact_database_url,
    resolve_database_url,
)
from aura.db.repository import HistoryAction
from aura.schemas import Scope, StateField, StateItem, StateSource
from aura.services import StateManager


def _make_item(**overrides: object) -> StateItem:
    data: dict[str, object] = {
        "field": StateField.answer_length,
        "value": "concise",
        "confidence": 0.9,
        "source": StateSource.explicit,
        "timestamp": datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        "scope": Scope.long_term,
        "priority": 1,
        "active": True,
    }
    data.update(overrides)
    return StateItem.model_validate(data)


@pytest.fixture(scope="module")
def pg_test_db() -> Database:
    db_url = resolve_database_url(use_test_db=True)
    db = Database(database_url=db_url)
    assert db.safe_url.endswith("/aura_test") or "test" in db.safe_url.rsplit("/", 1)[-1]
    db.initialize()
    return db


@pytest.fixture(autouse=True)
def clean_test_tables(pg_test_db: Database) -> Iterator[None]:
    def _truncate() -> None:
        with pg_test_db.transaction() as conn:
            conn.execute("TRUNCATE TABLE state_history, state_items RESTART IDENTITY CASCADE")

    _truncate()
    yield
    _truncate()


@pytest.fixture
def manager(pg_test_db: Database) -> StateManager:
    return StateManager(StateRepository(pg_test_db))


def test_database_connection_and_repeatable_initialization(pg_test_db: Database) -> None:
    assert pg_test_db.check_connection() is True
    created_again = ensure_database_exists(resolve_database_url(use_test_db=True))
    assert created_again is False
    pg_test_db.initialize()

    with pg_test_db.connect() as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
        ).fetchall()
    assert [row["tablename"] for row in rows] == ["state_history", "state_items"]


def test_database_connection_failures_and_redaction() -> None:
    raw = "postgresql://postgres:super_secret_pw@localhost:5432/aura_test"
    assert redact_database_url(raw) == "postgresql://postgres:***@localhost:5432/aura_test"

    bad_db = Database("postgresql://postgres:super_secret_pw@127.0.0.1:59999/aura_test", connect_timeout=1)
    with pytest.raises(DatabaseConnectionError) as exc_info:
        bad_db.connect()
    assert "super_secret_pw" not in str(exc_info.value)
    assert "***" in str(exc_info.value)

    with pytest.raises(DatabaseConnectionError, match="PostgreSQL is required"):
        Database("sqlite:///tmp/not_allowed.db")


def test_state_creation_and_retrieval(manager: StateManager) -> None:
    item1 = _make_item(field=StateField.answer_length, value="concise")
    item2 = _make_item(field=StateField.language, value="Hindi", priority=3)

    created1 = manager.add_state("user_1", item1)
    created2 = manager.add_state("user_1", item2)

    assert created1.id > 0
    assert created1.user_id == "user_1"
    assert created1.to_state_item() == item1

    fetched = manager.get_state_item(created1.id, user_id="user_1")
    assert fetched == created1
    assert manager.get_state_item(999999, user_id="user_1") is None

    all_items = manager.get_state("user_1")
    assert [item.id for item in all_items] == [created2.id, created1.id]


def test_long_term_and_temporary_scopes_and_confidence_priority(manager: StateManager) -> None:
    lt_item = manager.add_state(
        "user_scope",
        _make_item(
            field=StateField.answer_length,
            value="concise",
            confidence=0.0,
            priority=1,
            scope=Scope.long_term,
        ),
    )
    temp_item = manager.add_state(
        "user_scope",
        _make_item(
            field=StateField.answer_length,
            value="detailed",
            confidence=1.0,
            priority=10,
            scope=Scope.temporary,
            source=StateSource.inferred,
        ),
    )

    lt_items = manager.get_state("user_scope", scope=Scope.long_term)
    temp_items = manager.get_state("user_scope", scope=Scope.temporary)
    assert [i.id for i in lt_items] == [lt_item.id]
    assert lt_items[0].confidence == 0.0
    assert [i.id for i in temp_items] == [temp_item.id]
    assert temp_items[0].confidence == 1.0
    assert temp_items[0].priority == 10


def test_state_update_preserves_history(manager: StateManager) -> None:
    v1 = _make_item(field=StateField.answer_length, value="concise", confidence=0.8, priority=1)
    created = manager.add_state("user_hist", v1)

    v2 = _make_item(
        field=StateField.answer_length,
        value="detailed",
        confidence=0.95,
        source=StateSource.feedback,
        priority=5,
        timestamp=datetime(2026, 12, 6, 13, 0, 0, tzinfo=timezone.utc),
    )
    updated = manager.update_state(created.id, v2, user_id="user_hist")

    assert updated.value == "detailed"
    assert updated.confidence == 0.95
    assert updated.priority == 5

    history = manager.get_history("user_hist", state_item_id=created.id)
    assert len(history) == 2
    assert history[0].version == 1
    assert history[0].action == HistoryAction.created
    assert history[0].previous_state is None
    assert history[0].new_state == v1

    assert history[1].version == 2
    assert history[1].action == HistoryAction.updated
    assert history[1].previous_state == v1
    assert history[1].new_state == v2


def test_state_deactivation_preserves_history(manager: StateManager) -> None:
    initial = _make_item(field=StateField.language, value="English")
    created = manager.add_state("user_deact", initial)

    deactivated = manager.deactivate_state(created.id, user_id="user_deact")
    assert deactivated.active is False

    assert manager.get_state("user_deact", active_only=True) == []
    inactive = manager.get_state("user_deact", active_only=False)
    assert len(inactive) == 1
    assert inactive[0].active is False

    history = manager.get_history("user_deact", state_item_id=created.id)
    assert [entry.action for entry in history] == [
        HistoryAction.created,
        HistoryAction.deactivated,
    ]
    assert history[1].previous_state is not None
    assert history[1].previous_state.active is True
    assert history[1].new_state is not None
    assert history[1].new_state.active is False


def test_invalid_data_and_missing_item_rejected(manager: StateManager) -> None:
    with pytest.raises(ValueError, match="user_id"):
        manager.add_state("   ", _make_item())

    with pytest.raises(ValidationError):
        manager.add_state(
            "user_bad",
            {
                "field": "answer_length",
                "value": "Hindi",
                "confidence": 0.9,
                "source": "explicit",
                "timestamp": "2026-12-06T12:00:00Z",
                "scope": "long_term",
                "priority": 1,
                "active": True,
            },
        )

    with pytest.raises(ValidationError):
        manager.add_state(
            "user_bad",
            {
                "field": "answer_length",
                "value": "concise",
                "confidence": 1.2,
                "source": "explicit",
                "timestamp": "2026-12-06T12:00:00Z",
                "scope": "long_term",
                "priority": 1,
                "active": True,
            },
        )

    assert manager.get_state("user_bad", active_only=False) == []

    with pytest.raises(StateNotFoundError):
        manager.update_state(999999, _make_item(), user_id="user_bad")

    with pytest.raises(StateNotFoundError):
        manager.deactivate_state(999999, user_id="user_bad")


def test_transaction_rollback_leaves_state_and_history_unchanged(pg_test_db: Database) -> None:
    repo = StateRepository(pg_test_db)
    v1 = _make_item(field=StateField.example_style, value="code")
    created = repo.create_item("user_tx", v1)

    v2 = _make_item(field=StateField.example_style, value="theoretical")
    with pytest.raises(RuntimeError, match="simulated failure"):
        with pg_test_db.transaction() as conn:
            repo.update_item(created.id, v2, user_id="user_tx", conn=conn)
            raise RuntimeError("simulated failure")

    current = repo.get_item(created.id, user_id="user_tx")
    assert current is not None
    assert current.value == "code"

    history = repo.get_history("user_tx", state_item_id=created.id)
    assert len(history) == 1
    assert history[0].action == HistoryAction.created
