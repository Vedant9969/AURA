"""Typed PostgreSQL repository for state_items and state_history."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from typing import Any

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict

from aura.db.database import Database, StateNotFoundError
from aura.schemas import Scope, StateField, StateItem, StateSource


class HistoryAction(str, Enum):
    created = "created"
    updated = "updated"
    deactivated = "deactivated"


class StoredStateItem(BaseModel):
    """Persisted user-state record linked to a user_id and database id."""

    model_config = ConfigDict(extra="forbid")

    id: int
    user_id: str
    field: StateField
    value: str
    confidence: float
    source: StateSource
    timestamp: datetime
    scope: Scope
    priority: int
    active: bool
    expires_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    def to_state_item(self) -> StateItem:
        """Convert this stored record back into a Module 2 StateItem."""
        return StateItem(
            field=self.field,
            value=self.value,
            confidence=self.confidence,
            source=self.source,
            timestamp=self.timestamp,
            scope=self.scope,
            priority=self.priority,
            active=self.active,
        )


class StateHistoryEntry(BaseModel):
    """Immutable audit record preserving previous and new StateItem snapshots."""

    model_config = ConfigDict(extra="forbid")

    id: int
    state_item_id: int
    user_id: str
    version: int
    action: HistoryAction
    previous_state: StateItem | None = None
    new_state: StateItem | None = None
    changed_at: datetime


_STATE_ITEM_COLUMNS = (
    "id, user_id, field, value, confidence, source, timestamp, "
    "scope, priority, active, expires_at, created_at, updated_at"
)
_HISTORY_COLUMNS = (
    "id, state_item_id, user_id, version, action, previous_state, new_state, changed_at"
)


def _row_to_stored_item(row: Mapping[str, Any]) -> StoredStateItem:
    return StoredStateItem(
        id=int(row["id"]),
        user_id=str(row["user_id"]),
        field=StateField(row["field"]),
        value=str(row["value"]),
        confidence=float(row["confidence"]),
        source=StateSource(row["source"]),
        timestamp=row["timestamp"],
        scope=Scope(row["scope"]),
        priority=int(row["priority"]),
        active=bool(row["active"]),
        expires_at=row.get("expires_at"),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_history_entry(row: Mapping[str, Any]) -> StateHistoryEntry:
    prev_raw = row["previous_state"]
    new_raw = row["new_state"]
    return StateHistoryEntry(
        id=int(row["id"]),
        state_item_id=int(row["state_item_id"]),
        user_id=str(row["user_id"]),
        version=int(row["version"]),
        action=HistoryAction(row["action"]),
        previous_state=StateItem.model_validate(prev_raw) if prev_raw is not None else None,
        new_state=StateItem.model_validate(new_raw) if new_raw is not None else None,
        changed_at=row["changed_at"],
    )


class StateRepository:
    """PostgreSQL persistence for state items and transactional state history."""

    def __init__(self, database: Database) -> None:
        self._db = database

    @contextmanager
    def _use_conn(
        self, conn: psycopg.Connection[dict[str, object]] | None
    ) -> Iterator[psycopg.Connection[dict[str, object]]]:
        if conn is not None:
            yield conn
            return
        with self._db.transaction() as tx_conn:
            yield tx_conn

    def create_item(
        self,
        user_id: str,
        item: StateItem,
        *,
        expires_at: datetime | None = None,
        conn: psycopg.Connection[dict[str, object]] | None = None,
    ) -> StoredStateItem:
        """Insert a new state item and record its initial history snapshot."""
        with self._use_conn(conn) as tx_conn:
            with tx_conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO state_items (
                        user_id, field, value, confidence, source,
                        timestamp, scope, priority, active, expires_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING {_STATE_ITEM_COLUMNS}
                    """,
                    (
                        user_id,
                        item.field.value,
                        item.value,
                        item.confidence,
                        item.source.value,
                        item.timestamp,
                        item.scope.value,
                        item.priority,
                        item.active,
                        expires_at,
                    ),
                )
                created_row = cur.fetchone()
                assert created_row is not None
                stored = _row_to_stored_item(created_row)
                self._insert_history(
                    cur,
                    state_item_id=stored.id,
                    user_id=stored.user_id,
                    action=HistoryAction.created,
                    previous_state=None,
                    new_state=stored.to_state_item(),
                )
                return stored

    def get_items(
        self,
        user_id: str,
        *,
        active_only: bool = True,
        scope: Scope | None = None,
        field: StateField | None = None,
        conn: psycopg.Connection[dict[str, object]] | None = None,
    ) -> list[StoredStateItem]:
        """Retrieve state items for a user with optional active, scope, and field filters."""
        clauses = ["user_id = %s"]
        params: list[object] = [user_id]
        if active_only:
            clauses.append("active = TRUE")
        if scope is not None:
            clauses.append("scope = %s")
            params.append(scope.value)
        if field is not None:
            clauses.append("field = %s")
            params.append(field.value)

        where_sql = " AND ".join(clauses)
        query = f"""
            SELECT {_STATE_ITEM_COLUMNS}
            FROM state_items
            WHERE {where_sql}
            ORDER BY priority DESC, timestamp DESC, id ASC
        """
        with self._use_conn(conn) as tx_conn:
            with tx_conn.cursor() as cur:
                cur.execute(query, params)
                return [_row_to_stored_item(row) for row in cur.fetchall()]

    def get_item(
        self,
        item_id: int,
        *,
        user_id: str | None = None,
        conn: psycopg.Connection[dict[str, object]] | None = None,
    ) -> StoredStateItem | None:
        """Retrieve a single state item by id (optionally scoped to user_id)."""
        query = f"SELECT {_STATE_ITEM_COLUMNS} FROM state_items WHERE id = %s"
        params: list[object] = [item_id]
        if user_id is not None:
            query += " AND user_id = %s"
            params.append(user_id)

        with self._use_conn(conn) as tx_conn:
            with tx_conn.cursor() as cur:
                cur.execute(query, params)
                row = cur.fetchone()
                return _row_to_stored_item(row) if row is not None else None

    def update_item(
        self,
        item_id: int,
        item: StateItem,
        *,
        user_id: str | None = None,
        expires_at: datetime | None = None,
        conn: psycopg.Connection[dict[str, object]] | None = None,
    ) -> StoredStateItem:
        """Update a state item and preserve its previous snapshot in state_history."""
        with self._use_conn(conn) as tx_conn:
            with tx_conn.cursor() as cur:
                existing = self._lock_item(cur, item_id=item_id, user_id=user_id)
                previous_snapshot = existing.to_state_item()

                cur.execute(
                    f"""
                    UPDATE state_items
                    SET field = %s,
                        value = %s,
                        confidence = %s,
                        source = %s,
                        timestamp = %s,
                        scope = %s,
                        priority = %s,
                        active = %s,
                        expires_at = %s,
                        updated_at = NOW()
                    WHERE id = %s
                    RETURNING {_STATE_ITEM_COLUMNS}
                    """,
                    (
                        item.field.value,
                        item.value,
                        item.confidence,
                        item.source.value,
                        item.timestamp,
                        item.scope.value,
                        item.priority,
                        item.active,
                        expires_at,
                        item_id,
                    ),
                )
                updated_row = cur.fetchone()
                assert updated_row is not None
                updated = _row_to_stored_item(updated_row)

                self._insert_history(
                    cur,
                    state_item_id=updated.id,
                    user_id=updated.user_id,
                    action=HistoryAction.updated,
                    previous_state=previous_snapshot,
                    new_state=updated.to_state_item(),
                )
                return updated

    def deactivate_item(
        self,
        item_id: int,
        *,
        user_id: str | None = None,
        conn: psycopg.Connection[dict[str, object]] | None = None,
    ) -> StoredStateItem:
        """Deactivate a state item and preserve its previous snapshot in state_history."""
        with self._use_conn(conn) as tx_conn:
            with tx_conn.cursor() as cur:
                existing = self._lock_item(cur, item_id=item_id, user_id=user_id)
                previous_snapshot = existing.to_state_item()

                cur.execute(
                    f"""
                    UPDATE state_items
                    SET active = FALSE,
                        updated_at = NOW()
                    WHERE id = %s
                    RETURNING {_STATE_ITEM_COLUMNS}
                    """,
                    (item_id,),
                )
                updated_row = cur.fetchone()
                assert updated_row is not None
                deactivated = _row_to_stored_item(updated_row)

                self._insert_history(
                    cur,
                    state_item_id=deactivated.id,
                    user_id=deactivated.user_id,
                    action=HistoryAction.deactivated,
                    previous_state=previous_snapshot,
                    new_state=deactivated.to_state_item(),
                )
                return deactivated

    def get_history(
        self,
        user_id: str,
        *,
        state_item_id: int | None = None,
        conn: psycopg.Connection[dict[str, object]] | None = None,
    ) -> list[StateHistoryEntry]:
        """Retrieve ordered state history entries for a user (optionally filtered by item id)."""
        clauses = ["user_id = %s"]
        params: list[object] = [user_id]
        if state_item_id is not None:
            clauses.append("state_item_id = %s")
            params.append(state_item_id)

        where_sql = " AND ".join(clauses)
        query = f"""
            SELECT {_HISTORY_COLUMNS}
            FROM state_history
            WHERE {where_sql}
            ORDER BY changed_at ASC, id ASC
        """
        with self._use_conn(conn) as tx_conn:
            with tx_conn.cursor() as cur:
                cur.execute(query, params)
                return [_row_to_history_entry(row) for row in cur.fetchall()]

    @staticmethod
    def _lock_item(
        cur: psycopg.Cursor[dict[str, object]],
        *,
        item_id: int,
        user_id: str | None,
    ) -> StoredStateItem:
        query = f"SELECT {_STATE_ITEM_COLUMNS} FROM state_items WHERE id = %s"
        params: list[object] = [item_id]
        if user_id is not None:
            query += " AND user_id = %s"
            params.append(user_id)
        query += " FOR UPDATE"
        cur.execute(query, params)
        row = cur.fetchone()
        if row is None:
            raise StateNotFoundError(f"State item id={item_id} was not found.")
        return _row_to_stored_item(row)

    @staticmethod
    def _insert_history(
        cur: psycopg.Cursor[dict[str, object]],
        *,
        state_item_id: int,
        user_id: str,
        action: HistoryAction,
        previous_state: StateItem | None,
        new_state: StateItem | None,
    ) -> None:
        cur.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version FROM state_history WHERE state_item_id = %s",
            (state_item_id,),
        )
        version_row = cur.fetchone()
        assert version_row is not None
        next_version = int(version_row["next_version"])

        cur.execute(
            """
            INSERT INTO state_history (
                state_item_id, user_id, version, action, previous_state, new_state
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                state_item_id,
                user_id,
                next_version,
                action.value,
                Jsonb(previous_state.model_dump(mode="json")) if previous_state is not None else None,
                Jsonb(new_state.model_dump(mode="json")) if new_state is not None else None,
            ),
        )
