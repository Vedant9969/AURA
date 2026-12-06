"""Deterministic relevance-based memory retrieval over effective PostgreSQL state."""

from __future__ import annotations

import re

from collections.abc import Mapping

from aura.agent.state import MemoryReference
from aura.db.repository import StoredStateItem
from aura.schemas import StateField
from aura.services.conflict_resolver import ConflictResolver
from aura.services.state_manager import StateManager

_WORD_RE = re.compile(r"[a-z0-9]+")
_GOAL_CUES = frozenset(
    {
        "goal",
        "goals",
        "study",
        "learn",
        "learning",
        "prepare",
        "preparing",
        "plan",
        "focus",
        "revise",
        "revision",
        "viva",
        "exam",
        "next",
        "project",
        "working",
    }
)
_EXPLANATION_CUES = frozenset(
    {
        "explain",
        "how",
        "why",
        "what",
        "teach",
        "example",
        "examples",
        "show",
        "write",
        "code",
        "compare",
        "difference",
        "guide",
        "help",
    }
)
_STOPWORDS = frozenset({"a", "an", "and", "for", "in", "my", "of", "on", "the", "to", "with"})


def _tokens(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _select_relevant_from_effective(
    effective: Mapping[StateField, StoredStateItem],
    query: str,
) -> tuple[list[StoredStateItem], list[MemoryReference]]:
    """Apply AURA's deterministic intent filter over a field->item effective map."""
    query_tokens = _tokens(query)
    is_explanation_query = bool(query_tokens & _EXPLANATION_CUES)
    is_goal_query = bool(query_tokens & _GOAL_CUES)

    selected_items: list[StoredStateItem] = []
    references: list[MemoryReference] = []

    for field in (
        StateField.language,
        StateField.answer_length,
        StateField.urgency,
        StateField.knowledge_level,
        StateField.example_style,
        StateField.current_goal,
    ):
        item = effective.get(field)
        if item is None:
            continue

        reason: str | None = None
        if field in {StateField.language, StateField.answer_length, StateField.urgency}:
            reason = "active_response_delivery_preference"
        elif field in {StateField.knowledge_level, StateField.example_style}:
            if is_explanation_query or not any(ch.isdigit() for ch in query):
                reason = "relevant_explanation_preference"
        elif field == StateField.current_goal:
            goal_tokens = _tokens(item.value)
            if (goal_tokens & query_tokens) or is_goal_query:
                reason = "query_relevant_goal"

        if reason is not None:
            selected_items.append(item)
            references.append(
                MemoryReference(
                    id=item.id,
                    field=item.field,
                    value=item.value,
                    scope=item.scope,
                    source=item.source,
                    priority=item.priority,
                    reason=reason,
                )
            )

    return selected_items, references


def get_unresolved_fifo_state(
    state_manager: StateManager,
    user_id: str,
) -> dict[StateField, StoredStateItem]:
    """Return oldest active state row per field without conflict resolution (A2 ablation)."""
    active_items = state_manager.get_state(user_id, active_only=True)
    ordered = sorted(active_items, key=lambda item: (item.created_at, item.id))
    naive: dict[StateField, StoredStateItem] = {}
    for item in ordered:
        if item.field not in naive:
            naive[item.field] = item
    return naive


def retrieve_relevant_memory(
    resolver: ConflictResolver,
    user_id: str,
    query: str,
    *,
    effective_override: Mapping[StateField, StoredStateItem] | None = None,
    selective: bool = True,
) -> tuple[list[StoredStateItem], list[MemoryReference]]:
    """Retrieve effective state items for the query (with optional selective filtering)."""
    effective = (
        effective_override
        if effective_override is not None
        else resolver.get_effective_state(user_id)
    )
    if selective:
        return _select_relevant_from_effective(effective, query)

    selected_items: list[StoredStateItem] = []
    references: list[MemoryReference] = []
    for field in (
        StateField.language,
        StateField.answer_length,
        StateField.urgency,
        StateField.knowledge_level,
        StateField.example_style,
        StateField.current_goal,
    ):
        item = effective.get(field)
        if item is None:
            continue
        selected_items.append(item)
        references.append(
            MemoryReference(
                id=item.id,
                field=item.field,
                value=item.value,
                scope=item.scope,
                source=item.source,
                priority=item.priority,
                reason="unfiltered_all_active_state",
            )
        )
    return selected_items, references
