"""Deterministic conflict resolution for AURA evolving user state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aura.db.repository import StoredStateItem
from aura.schemas import OperationType, Scope, StateField, StateItem, StateOperation, StateSource
from aura.services.state_manager import StateManager

_SOURCE_RANK: dict[StateSource, int] = {
    StateSource.inferred: 1,
    StateSource.feedback: 2,
    StateSource.explicit: 3,
}


class ResolutionOutcome(str, Enum):
    accept_new = "accept_new"
    update_existing = "update_existing"
    keep_existing = "keep_existing"
    temporary_override = "temporary_override"
    revoke_existing = "revoke_existing"


class ResolutionResult(BaseModel):
    """Structured conflict-resolution decision and audit explanation."""

    model_config = ConfigDict(extra="forbid")

    outcome: ResolutionOutcome
    field: StateField | None = None
    decision: str
    explanation: str
    active_item: StoredStateItem | None = None
    previous_item: StoredStateItem | None = None
    expired_items: list[StoredStateItem] = Field(default_factory=list)
    affected_items: list[StoredStateItem] = Field(default_factory=list)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string.")
    return user_id.strip()


def _pick_highest_precedence(items: Sequence[StoredStateItem]) -> StoredStateItem | None:
    if not items:
        return None
    return max(items, key=lambda item: (item.priority, _as_utc(item.timestamp), item.id))


def _decide_same_scope_conflict(
    existing: StoredStateItem,
    candidate: StateItem,
) -> tuple[ResolutionOutcome, str, str]:
    """Return (outcome, decision_code, explanation) for two items in the same field & scope."""
    if candidate.value.strip() == existing.value.strip():
        return (
            ResolutionOutcome.keep_existing,
            "same_value_repeated",
            f"Active {existing.scope.value} state for {existing.field.value} already has value '{existing.value}'.",
        )

    cand_ts = _as_utc(candidate.timestamp)
    exist_ts = _as_utc(existing.timestamp)
    if cand_ts < exist_ts:
        return (
            ResolutionOutcome.keep_existing,
            "older_timestamp_rejected",
            (
                f"Incoming {candidate.field.value}='{candidate.value}' ({cand_ts.isoformat()}) is older than "
                f"active state '{existing.value}' ({exist_ts.isoformat()})."
            ),
        )

    cand_is_inferred = candidate.source == StateSource.inferred
    exist_is_inferred = existing.source == StateSource.inferred

    if cand_is_inferred and not exist_is_inferred:
        return (
            ResolutionOutcome.keep_existing,
            "inferred_cannot_override_explicit",
            (
                f"Inferred {candidate.field.value}='{candidate.value}' cannot supersede active "
                f"{existing.source.value} state '{existing.value}'."
            ),
        )

    if not cand_is_inferred and exist_is_inferred:
        return (
            ResolutionOutcome.update_existing,
            "explicit_supersedes_inferred",
            (
                f"New {candidate.source.value} {candidate.field.value}='{candidate.value}' supersedes older "
                f"inferred state '{existing.value}'."
            ),
        )

    if candidate.priority < existing.priority:
        return (
            ResolutionOutcome.keep_existing,
            "lower_priority_rejected",
            (
                f"Existing {existing.field.value}='{existing.value}' (priority={existing.priority}) has higher "
                f"priority than incoming '{candidate.value}' (priority={candidate.priority})."
            ),
        )

    if candidate.priority > existing.priority:
        return (
            ResolutionOutcome.update_existing,
            "higher_priority_wins",
            (
                f"Incoming {candidate.field.value}='{candidate.value}' (priority={candidate.priority}) supersedes "
                f"'{existing.value}' (priority={existing.priority})."
            ),
        )

    return (
        ResolutionOutcome.update_existing,
        "newer_same_tier_wins",
        (
            f"Newer {candidate.source.value} {candidate.field.value}='{candidate.value}' replaces "
            f"'{existing.value}' (prior state preserved in history)."
        ),
    )


class ConflictResolver:
    """Deterministic conflict resolution built on top of StateManager."""

    def __init__(self, state_manager: StateManager | None = None) -> None:
        self._manager = state_manager or StateManager()

    def expire_temporary_states(
        self,
        user_id: str,
        *,
        at_time: datetime | None = None,
    ) -> list[StoredStateItem]:
        """Deactivate any active temporary state items whose expires_at <= at_time."""
        clean_user = _validate_user_id(user_id)
        now_utc = _as_utc(at_time or datetime.now(timezone.utc))
        active_temp = self._manager.get_state(clean_user, active_only=True, scope=Scope.temporary)

        expired: list[StoredStateItem] = []
        for item in active_temp:
            if item.expires_at is not None and _as_utc(item.expires_at) <= now_utc:
                expired.append(self._manager.deactivate_state(item.id, user_id=clean_user))
        return expired

    def get_effective_state(
        self,
        user_id: str,
        *,
        at_time: datetime | None = None,
        auto_expire: bool = True,
    ) -> dict[StateField, StoredStateItem]:
        """Return effective active state per field (temporary overrides preserved long_term)."""
        clean_user = _validate_user_id(user_id)
        now_utc = _as_utc(at_time or datetime.now(timezone.utc))
        if auto_expire:
            self.expire_temporary_states(clean_user, at_time=now_utc)

        active_items = self._manager.get_state(clean_user, active_only=True)
        by_field_scope: dict[tuple[StateField, Scope], list[StoredStateItem]] = {}
        for item in active_items:
            if (
                not auto_expire
                and item.scope == Scope.temporary
                and item.expires_at is not None
                and _as_utc(item.expires_at) <= now_utc
            ):
                continue
            by_field_scope.setdefault((item.field, item.scope), []).append(item)

        effective: dict[StateField, StoredStateItem] = {}
        for field in StateField:
            temp_winner = _pick_highest_precedence(by_field_scope.get((field, Scope.temporary), ()))
            if temp_winner is not None:
                effective[field] = temp_winner
                continue
            lt_winner = _pick_highest_precedence(by_field_scope.get((field, Scope.long_term), ()))
            if lt_winner is not None:
                effective[field] = lt_winner
        return effective

    def resolve_item(
        self,
        user_id: str,
        candidate: StateItem | Mapping[str, Any],
        *,
        expires_at: datetime | None = None,
        at_time: datetime | None = None,
    ) -> ResolutionResult:
        """Resolve an incoming StateItem against existing user state."""
        clean_user = _validate_user_id(user_id)
        validated = (
            StateItem.model_validate(candidate.model_dump())
            if isinstance(candidate, StateItem)
            else StateItem.model_validate(candidate)
        )
        if not validated.active:
            raise ValueError("Incoming candidate StateItem must have active=True; use revoke_state to deactivate.")

        if expires_at is not None:
            if validated.scope != Scope.temporary:
                raise ValueError("expires_at is only valid for temporary scope items.")
            if _as_utc(expires_at) <= _as_utc(validated.timestamp):
                raise ValueError("expires_at must be strictly after candidate timestamp.")

        effective_now = _as_utc(at_time or validated.timestamp)
        expired = self.expire_temporary_states(clean_user, at_time=effective_now)

        same_scope_active = self._manager.get_state(
            clean_user,
            active_only=True,
            scope=validated.scope,
            field=validated.field,
        )
        existing = _pick_highest_precedence(same_scope_active)

        if existing is None:
            created = self._manager.add_state(clean_user, validated, expires_at=expires_at)
            if validated.scope == Scope.temporary:
                long_term_active = self._manager.get_state(
                    clean_user,
                    active_only=True,
                    scope=Scope.long_term,
                    field=validated.field,
                )
                lt_item = _pick_highest_precedence(long_term_active)
                if lt_item is not None:
                    return ResolutionResult(
                        outcome=ResolutionOutcome.temporary_override,
                        field=validated.field,
                        decision="temporary_override_long_term",
                        explanation=(
                            f"Temporary {validated.field.value}='{validated.value}' overrides preserved "
                            f"long-term value '{lt_item.value}'."
                        ),
                        active_item=created,
                        previous_item=lt_item,
                        expired_items=expired,
                        affected_items=[created],
                    )
            return ResolutionResult(
                outcome=ResolutionOutcome.accept_new,
                field=validated.field,
                decision="no_conflict_accept_new",
                explanation=f"Accepted new {validated.scope.value} {validated.field.value}='{validated.value}'.",
                active_item=created,
                previous_item=None,
                expired_items=expired,
                affected_items=[created],
            )

        outcome, decision, explanation = _decide_same_scope_conflict(existing, validated)
        if outcome == ResolutionOutcome.keep_existing:
            return ResolutionResult(
                outcome=ResolutionOutcome.keep_existing,
                field=validated.field,
                decision=decision,
                explanation=explanation,
                active_item=existing,
                previous_item=existing,
                expired_items=expired,
                affected_items=[],
            )

        updated = self._manager.update_state(
            existing.id,
            validated,
            user_id=clean_user,
            expires_at=expires_at,
        )
        return ResolutionResult(
            outcome=ResolutionOutcome.update_existing,
            field=validated.field,
            decision=decision,
            explanation=explanation,
            active_item=updated,
            previous_item=existing,
            expired_items=expired,
            affected_items=[updated],
        )

    def revoke_state(
        self,
        user_id: str,
        field: StateField | str,
        *,
        scope: Scope | str | None = None,
        at_time: datetime | None = None,
    ) -> ResolutionResult:
        """Revoke active state item(s) for a field (optionally restricted to scope)."""
        clean_user = _validate_user_id(user_id)
        parsed_field = StateField(field)
        parsed_scope = Scope(scope) if scope is not None else None

        expired = self.expire_temporary_states(clean_user, at_time=at_time)
        targets = self._manager.get_state(
            clean_user,
            active_only=True,
            scope=parsed_scope,
            field=parsed_field,
        )
        if not targets:
            return ResolutionResult(
                outcome=ResolutionOutcome.keep_existing,
                field=parsed_field,
                decision="nothing_to_revoke",
                explanation=f"No active state found for {parsed_field.value} to revoke.",
                active_item=None,
                previous_item=None,
                expired_items=expired,
                affected_items=[],
            )

        deactivated = [
            self._manager.deactivate_state(item.id, user_id=clean_user)
            for item in targets
        ]
        effective = self.get_effective_state(clean_user, at_time=at_time, auto_expire=False)
        remaining_effective = effective.get(parsed_field)
        note = (
            f" Preserved {remaining_effective.scope.value} value '{remaining_effective.value}' is now effective."
            if remaining_effective is not None
            else ""
        )
        return ResolutionResult(
            outcome=ResolutionOutcome.revoke_existing,
            field=parsed_field,
            decision="revoked_active_state",
            explanation=f"Revoked {len(deactivated)} active {parsed_field.value} item(s).{note}",
            active_item=remaining_effective,
            previous_item=targets[0],
            expired_items=expired,
            affected_items=deactivated,
        )

    def resolve_operation(
        self,
        user_id: str,
        operation: StateOperation | Mapping[str, Any],
        *,
        confidence: float = 0.9,
        source: StateSource | str = StateSource.explicit,
        timestamp: datetime | None = None,
        priority: int = 1,
        expires_at: datetime | None = None,
        at_time: datetime | None = None,
    ) -> ResolutionResult:
        """Resolve a Module 3 StateOperation against current user state."""
        clean_user = _validate_user_id(user_id)
        parsed_op = (
            StateOperation.model_validate(operation.model_dump())
            if isinstance(operation, StateOperation)
            else StateOperation.model_validate(operation)
        )

        if parsed_op.operation == OperationType.none:
            return ResolutionResult(
                outcome=ResolutionOutcome.keep_existing,
                field=None,
                decision="no_op",
                explanation="No state operation to apply (operation='none').",
            )

        if parsed_op.operation == OperationType.revoke:
            assert parsed_op.field is not None
            return self.revoke_state(
                clean_user,
                parsed_op.field,
                scope=parsed_op.scope,
                at_time=at_time,
            )

        assert parsed_op.field is not None
        assert parsed_op.value is not None
        assert parsed_op.scope is not None

        candidate = StateItem(
            field=parsed_op.field,
            value=parsed_op.value,
            confidence=confidence,
            source=StateSource(source),
            timestamp=timestamp or datetime.now(timezone.utc),
            scope=parsed_op.scope,
            priority=priority,
            active=True,
        )
        return self.resolve_item(
            clean_user,
            candidate,
            expires_at=expires_at,
            at_time=at_time,
        )

    def apply_operations(
        self,
        user_id: str,
        operations: Sequence[StateOperation | Mapping[str, Any]],
        *,
        confidence: float = 0.9,
        source: StateSource | str = StateSource.explicit,
        timestamp: datetime | None = None,
        priority: int = 1,
        expires_at: datetime | None = None,
        at_time: datetime | None = None,
    ) -> list[ResolutionResult]:
        """Resolve a sequence of StateOperations in order."""
        results: list[ResolutionResult] = []
        for op in operations:
            op_scope = (
                (op.scope.value if op.scope is not None else None)
                if isinstance(op, StateOperation)
                else op.get("scope")
            )
            op_expires = expires_at if op_scope == Scope.temporary.value else None
            results.append(
                self.resolve_operation(
                    user_id,
                    op,
                    confidence=confidence,
                    source=source,
                    timestamp=timestamp,
                    priority=priority,
                    expires_at=op_expires,
                    at_time=at_time,
                )
            )
        return results
