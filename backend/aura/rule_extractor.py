"""Deterministic regex/keyword fallback extractor for user-state operations."""

from __future__ import annotations

import re
from collections.abc import Sequence

from aura.schemas import (
    OperationType,
    Scope,
    StateField,
    StateItem,
    StateOperation,
)

_TEMPORARY_RE = re.compile(
    r"\b(this time|this question|just once|for this one|just for this)\b",
    re.IGNORECASE,
)
_LONG_TERM_RE = re.compile(
    r"\b(from now on|always|going forward)\b",
    re.IGNORECASE,
)

_CONCISE_RE = re.compile(r"\b(concise|brief|short)\b", re.IGNORECASE)
_DETAILED_RE = re.compile(r"\b(detailed|in depth|in-depth|in detail)\b", re.IGNORECASE)

_BEGINNER_RE = re.compile(r"\bbeginner\b", re.IGNORECASE)
_INTERMEDIATE_RE = re.compile(r"\bintermediate\b", re.IGNORECASE)
_ADVANCED_RE = re.compile(r"\badvanced\b", re.IGNORECASE)

_HINDI_RE = re.compile(r"\bhindi\b", re.IGNORECASE)
_ENGLISH_RE = re.compile(r"\benglish\b", re.IGNORECASE)


def extract_with_rules(
    message: str,
    prior_state: Sequence[StateItem] | None = None,
) -> list[StateOperation]:
    """Extract state operations using deterministic keyword and regex rules."""
    _ = prior_state
    is_temporary = bool(_TEMPORARY_RE.search(message))
    is_long_term = bool(_LONG_TERM_RE.search(message))

    if is_temporary:
        op_type = OperationType.override_once
        scope = Scope.temporary
    else:
        op_type = OperationType.set
        scope = Scope.long_term

    operations: list[StateOperation] = []

    # Answer length requires either an explicit duration cue or a length keyword.
    if _CONCISE_RE.search(message) and (is_long_term or is_temporary or "answer" in message.lower()):
        operations.append(
            StateOperation(
                field=StateField.answer_length,
                value="concise",
                scope=scope,
                operation=op_type,
            )
        )
    elif _DETAILED_RE.search(message) and (is_long_term or is_temporary or "answer" in message.lower() or "explain" in message.lower()):
        operations.append(
            StateOperation(
                field=StateField.answer_length,
                value="detailed",
                scope=scope,
                operation=op_type,
            )
        )

    if _BEGINNER_RE.search(message):
        operations.append(
            StateOperation(
                field=StateField.knowledge_level,
                value="beginner",
                scope=scope,
                operation=op_type,
            )
        )
    elif _INTERMEDIATE_RE.search(message):
        operations.append(
            StateOperation(
                field=StateField.knowledge_level,
                value="intermediate",
                scope=scope,
                operation=op_type,
            )
        )
    elif _ADVANCED_RE.search(message):
        operations.append(
            StateOperation(
                field=StateField.knowledge_level,
                value="advanced",
                scope=scope,
                operation=op_type,
            )
        )

    if _HINDI_RE.search(message):
        operations.append(
            StateOperation(
                field=StateField.language,
                value="Hindi",
                scope=scope,
                operation=op_type,
            )
        )
    elif _ENGLISH_RE.search(message):
        operations.append(
            StateOperation(
                field=StateField.language,
                value="English",
                scope=scope,
                operation=op_type,
            )
        )

    if not operations:
        return [StateOperation(operation=OperationType.none)]
    return operations
