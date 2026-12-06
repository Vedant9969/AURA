"""Tests for Module 5 ConflictResolver using real PostgreSQL (aura_test)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from aura.db import Database, StateRepository, resolve_database_url
from aura.db.repository import HistoryAction
from aura.schemas import OperationType, Scope, StateField, StateItem, StateOperation, StateSource
from aura.services import ConflictResolver, ResolutionOutcome, StateManager

T0 = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)


def _item(**overrides: object) -> StateItem:
    data: dict[str, object] = {
        "field": StateField.answer_length,
        "value": "concise",
        "confidence": 0.9,
        "source": StateSource.explicit,
        "timestamp": T0,
        "scope": Scope.long_term,
        "priority": 1,
        "active": True,
    }
    data.update(overrides)
    return StateItem.model_validate(data)


@pytest.fixture(scope="module")
def pg_test_db() -> Database:
    db = Database(database_url=resolve_database_url(use_test_db=True))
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


@pytest.fixture
def resolver(manager: StateManager) -> ConflictResolver:
    return ConflictResolver(manager)


def test_1_same_preference_repeated(resolver: ConflictResolver, manager: StateManager) -> None:
    first = resolver.resolve_item("u1", _item(value="concise"))
    assert first.outcome == ResolutionOutcome.accept_new

    second = resolver.resolve_item("u1", _item(value="concise", timestamp=T0 + timedelta(minutes=5)))
    assert second.outcome == ResolutionOutcome.keep_existing
    assert second.decision == "same_value_repeated"
    assert second.active_item is not None
    assert second.active_item.id == first.active_item.id
    assert len(manager.get_history("u1")) == 1


def test_2_new_explicit_conflicts_with_old_explicit(
    resolver: ConflictResolver, manager: StateManager
) -> None:
    first = resolver.resolve_item("u2", _item(value="concise", source=StateSource.explicit))
    assert first.outcome == ResolutionOutcome.accept_new

    second = resolver.resolve_item(
        "u2",
        _item(value="detailed", source=StateSource.explicit, timestamp=T0 + timedelta(minutes=10)),
    )
    assert second.outcome == ResolutionOutcome.update_existing
    assert second.decision == "newer_same_tier_wins"
    assert second.active_item is not None
    assert second.active_item.value == "detailed"
    assert second.previous_item is not None
    assert second.previous_item.value == "concise"

    effective = resolver.get_effective_state("u2")
    assert effective[StateField.answer_length].value == "detailed"
    assert len(manager.get_history("u2")) == 2


def test_3_new_explicit_replaces_old_inferred(resolver: ConflictResolver) -> None:
    resolver.resolve_item(
        "u3",
        _item(field=StateField.knowledge_level, value="beginner", source=StateSource.inferred, priority=5),
    )
    res = resolver.resolve_item(
        "u3",
        _item(
            field=StateField.knowledge_level,
            value="advanced",
            source=StateSource.explicit,
            priority=1,
            timestamp=T0 + timedelta(minutes=5),
        ),
    )
    assert res.outcome == ResolutionOutcome.update_existing
    assert res.decision == "explicit_supersedes_inferred"
    assert res.active_item is not None
    assert res.active_item.value == "advanced"


def test_4_new_inferred_conflicts_with_old_explicit(resolver: ConflictResolver) -> None:
    resolver.resolve_item(
        "u4",
        _item(field=StateField.language, value="English", source=StateSource.explicit),
    )
    res = resolver.resolve_item(
        "u4",
        _item(
            field=StateField.language,
            value="Hindi",
            source=StateSource.inferred,
            confidence=0.99,
            priority=10,
            timestamp=T0 + timedelta(minutes=5),
        ),
    )
    assert res.outcome == ResolutionOutcome.keep_existing
    assert res.decision == "inferred_cannot_override_explicit"
    assert res.active_item is not None
    assert res.active_item.value == "English"


def test_5_temporary_override_preserves_long_term(
    resolver: ConflictResolver, manager: StateManager
) -> None:
    lt_res = resolver.resolve_item("u5", _item(value="concise", scope=Scope.long_term))
    temp_res = resolver.resolve_item(
        "u5",
        _item(value="detailed", scope=Scope.temporary, timestamp=T0 + timedelta(minutes=1)),
        expires_at=T0 + timedelta(hours=1),
    )
    assert temp_res.outcome == ResolutionOutcome.temporary_override
    assert temp_res.previous_item is not None
    assert temp_res.previous_item.id == lt_res.active_item.id

    effective = resolver.get_effective_state("u5", at_time=T0 + timedelta(minutes=10))
    assert effective[StateField.answer_length].value == "detailed"
    assert effective[StateField.answer_length].scope == Scope.temporary

    lt_rows = manager.get_state("u5", active_only=True, scope=Scope.long_term)
    assert len(lt_rows) == 1
    assert lt_rows[0].value == "concise"


def test_6_temporary_override_expiration_restores_long_term(
    resolver: ConflictResolver, manager: StateManager
) -> None:
    resolver.resolve_item("u6", _item(value="concise", scope=Scope.long_term))
    temp_res = resolver.resolve_item(
        "u6",
        _item(value="detailed", scope=Scope.temporary, timestamp=T0 + timedelta(minutes=1)),
        expires_at=T0 + timedelta(minutes=30),
    )
    assert temp_res.active_item is not None

    effective_before = resolver.get_effective_state("u6", at_time=T0 + timedelta(minutes=15))
    assert effective_before[StateField.answer_length].value == "detailed"

    effective_after = resolver.get_effective_state("u6", at_time=T0 + timedelta(minutes=31))
    assert effective_after[StateField.answer_length].value == "concise"
    assert effective_after[StateField.answer_length].scope == Scope.long_term

    temp_row = manager.get_state_item(temp_res.active_item.id, user_id="u6")
    assert temp_row is not None
    assert temp_row.active is False

    temp_history = manager.get_history("u6", state_item_id=temp_res.active_item.id)
    assert [entry.action for entry in temp_history] == [
        HistoryAction.created,
        HistoryAction.deactivated,
    ]


def test_7_revocation_of_temporary_state(
    resolver: ConflictResolver, manager: StateManager
) -> None:
    resolver.resolve_item("u7", _item(value="concise", scope=Scope.long_term))
    temp_res = resolver.resolve_item(
        "u7",
        _item(value="detailed", scope=Scope.temporary, timestamp=T0 + timedelta(minutes=1)),
    )

    revoke_res = resolver.revoke_state("u7", StateField.answer_length, scope=Scope.temporary)
    assert revoke_res.outcome == ResolutionOutcome.revoke_existing
    assert revoke_res.active_item is not None
    assert revoke_res.active_item.value == "concise"
    assert revoke_res.active_item.scope == Scope.long_term
    assert len(revoke_res.affected_items) == 1
    assert revoke_res.affected_items[0].id == temp_res.active_item.id
    assert revoke_res.affected_items[0].active is False

    history = manager.get_history("u7", state_item_id=temp_res.active_item.id)
    assert history[-1].action == HistoryAction.deactivated


def test_8_revocation_of_long_term_state(
    resolver: ConflictResolver, manager: StateManager
) -> None:
    created = resolver.resolve_item("u8", _item(value="concise", scope=Scope.long_term))
    op = StateOperation(field=StateField.answer_length, operation=OperationType.revoke)
    revoke_res = resolver.resolve_operation("u8", op)

    assert revoke_res.outcome == ResolutionOutcome.revoke_existing
    assert revoke_res.active_item is None
    assert manager.get_state("u8", active_only=True) == []
    assert resolver.get_effective_state("u8") == {}

    history = manager.get_history("u8", state_item_id=created.active_item.id)
    assert [entry.action for entry in history] == [
        HistoryAction.created,
        HistoryAction.deactivated,
    ]


def test_9_older_information_after_newer_information(resolver: ConflictResolver) -> None:
    newer_ts = T0 + timedelta(hours=1)
    resolver.resolve_item("u9", _item(value="detailed", timestamp=newer_ts))

    older_res = resolver.resolve_item("u9", _item(value="concise", timestamp=T0))
    assert older_res.outcome == ResolutionOutcome.keep_existing
    assert older_res.decision == "older_timestamp_rejected"
    assert older_res.active_item is not None
    assert older_res.active_item.value == "detailed"


def test_10_priority_based_resolution(resolver: ConflictResolver) -> None:
    resolver.resolve_item("u10", _item(field=StateField.example_style, value="code", priority=10))

    low_prio = resolver.resolve_item(
        "u10",
        _item(
            field=StateField.example_style,
            value="theoretical",
            priority=2,
            timestamp=T0 + timedelta(minutes=5),
        ),
    )
    assert low_prio.outcome == ResolutionOutcome.keep_existing
    assert low_prio.decision == "lower_priority_rejected"
    assert low_prio.active_item is not None
    assert low_prio.active_item.value == "code"

    high_prio = resolver.resolve_item(
        "u10",
        _item(
            field=StateField.example_style,
            value="practical",
            priority=20,
            timestamp=T0 + timedelta(minutes=10),
        ),
    )
    assert high_prio.outcome == ResolutionOutcome.update_existing
    assert high_prio.decision == "higher_priority_wins"
    assert high_prio.active_item is not None
    assert high_prio.active_item.value == "practical"


def test_11_history_preservation_across_lifecycle(
    resolver: ConflictResolver, manager: StateManager
) -> None:
    r1 = resolver.resolve_item("u11", _item(value="concise", timestamp=T0))
    item_id = r1.active_item.id
    resolver.resolve_item("u11", _item(value="detailed", timestamp=T0 + timedelta(minutes=5)))
    resolver.revoke_state("u11", StateField.answer_length)

    history = manager.get_history("u11", state_item_id=item_id)
    assert [h.version for h in history] == [1, 2, 3]
    assert [h.action for h in history] == [
        HistoryAction.created,
        HistoryAction.updated,
        HistoryAction.deactivated,
    ]
    assert history[0].new_state is not None and history[0].new_state.value == "concise"
    assert history[1].previous_state is not None and history[1].previous_state.value == "concise"
    assert history[1].new_state is not None and history[1].new_state.value == "detailed"
    assert history[2].previous_state is not None and history[2].previous_state.active is True
    assert history[2].new_state is not None and history[2].new_state.active is False


def test_12_invalid_and_ambiguous_input_rejected(resolver: ConflictResolver) -> None:
    with pytest.raises(ValueError, match="user_id"):
        resolver.resolve_item("   ", _item())

    with pytest.raises(ValueError, match="active=True"):
        resolver.resolve_item("u12", _item(active=False))

    with pytest.raises(ValueError, match="temporary scope"):
        resolver.resolve_item("u12", _item(scope=Scope.long_term), expires_at=T0 + timedelta(hours=1))

    with pytest.raises(ValueError, match="strictly after"):
        resolver.resolve_item("u12", _item(scope=Scope.temporary), expires_at=T0 - timedelta(minutes=1))

    with pytest.raises(ValidationError):
        resolver.resolve_item(
            "u12",
            {
                "field": "answer_length",
                "value": "Hindi",
                "confidence": 0.8,
                "source": "explicit",
                "timestamp": T0,
                "scope": "long_term",
                "priority": 1,
                "active": True,
            },
        )


def test_13_no_conflicting_state_and_operations_batch(resolver: ConflictResolver) -> None:
    ops = [
        StateOperation(
            field=StateField.current_goal,
            value="Prepare for OS viva",
            scope=Scope.long_term,
            operation=OperationType.set,
        ),
        StateOperation(
            field=StateField.urgency,
            value="high",
            scope=Scope.temporary,
            operation=OperationType.set,
        ),
        StateOperation(operation=OperationType.none),
    ]
    results = resolver.apply_operations(
        "u13",
        ops,
        timestamp=T0,
        expires_at=T0 + timedelta(hours=2),
    )
    assert results[0].outcome == ResolutionOutcome.accept_new
    assert results[0].active_item is not None and results[0].active_item.expires_at is None
    assert results[1].outcome == ResolutionOutcome.accept_new
    assert results[1].active_item is not None and results[1].active_item.expires_at == T0 + timedelta(hours=2)
    assert results[2].outcome == ResolutionOutcome.keep_existing
    assert results[2].decision == "no_op"

    no_revoke = resolver.revoke_state("u13", StateField.language)
    assert no_revoke.outcome == ResolutionOutcome.keep_existing
    assert no_revoke.decision == "nothing_to_revoke"
