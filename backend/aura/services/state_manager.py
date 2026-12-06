"""Service layer above StateRepository with Module 2 schema validation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from aura.db.database import Database
from aura.db.repository import StateHistoryEntry, StateRepository, StoredStateItem
from aura.schemas import Scope, StateField, StateItem


def _validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string.")
    return user_id.strip()


def _validate_state_item(item: StateItem | Mapping[str, Any]) -> StateItem:
    if isinstance(item, StateItem):
        return StateItem.model_validate(item.model_dump())
    return StateItem.model_validate(item)


class StateManager:
    """Manage validated user state and history without conflict resolution."""

    def __init__(self, repository: StateRepository | None = None) -> None:
        self._repo = repository or StateRepository(Database())

    def add_state(
        self,
        user_id: str,
        item: StateItem | Mapping[str, Any],
        *,
        expires_at: datetime | None = None,
    ) -> StoredStateItem:
        """Validate and persist a new state item for user_id."""
        clean_user = _validate_user_id(user_id)
        validated_item = _validate_state_item(item)
        return self._repo.create_item(clean_user, validated_item, expires_at=expires_at)

    def get_state(
        self,
        user_id: str,
        *,
        active_only: bool = True,
        scope: Scope | str | None = None,
        field: StateField | str | None = None,
    ) -> list[StoredStateItem]:
        """Retrieve user state items filtered by active flag, scope, and field."""
        clean_user = _validate_user_id(user_id)
        parsed_scope = Scope(scope) if scope is not None else None
        parsed_field = StateField(field) if field is not None else None
        return self._repo.get_items(
            clean_user,
            active_only=active_only,
            scope=parsed_scope,
            field=parsed_field,
        )

    def get_state_item(
        self,
        item_id: int,
        *,
        user_id: str | None = None,
    ) -> StoredStateItem | None:
        """Retrieve a specific state item by id."""
        clean_user = _validate_user_id(user_id) if user_id is not None else None
        return self._repo.get_item(item_id, user_id=clean_user)

    def update_state(
        self,
        item_id: int,
        item: StateItem | Mapping[str, Any],
        *,
        user_id: str | None = None,
        expires_at: datetime | None = None,
    ) -> StoredStateItem:
        """Validate and update an existing state item while preserving history."""
        clean_user = _validate_user_id(user_id) if user_id is not None else None
        validated_item = _validate_state_item(item)
        return self._repo.update_item(
            item_id,
            validated_item,
            user_id=clean_user,
            expires_at=expires_at,
        )

    def deactivate_state(
        self,
        item_id: int,
        *,
        user_id: str | None = None,
    ) -> StoredStateItem:
        """Deactivate a state item while preserving its prior state in history."""
        clean_user = _validate_user_id(user_id) if user_id is not None else None
        return self._repo.deactivate_item(item_id, user_id=clean_user)

    def get_history(
        self,
        user_id: str,
        *,
        state_item_id: int | None = None,
    ) -> list[StateHistoryEntry]:
        """Retrieve chronological history entries for user_id."""
        clean_user = _validate_user_id(user_id)
        return self._repo.get_history(clean_user, state_item_id=state_item_id)
