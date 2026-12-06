"""PostgreSQL database and repository modules for AURA user state."""

from .database import (
    Database,
    DatabaseConnectionError,
    DatabaseError,
    StateNotFoundError,
    ensure_database_exists,
    init_db,
    redact_database_url,
    resolve_database_url,
)

from .repository import (
    HistoryAction,
    StateHistoryEntry,
    StateRepository,
    StoredStateItem,
)

__all__ = [
    "Database",
    "DatabaseConnectionError",
    "DatabaseError",
    "HistoryAction",
    "StateHistoryEntry",
    "StateNotFoundError",
    "StateRepository",
    "StoredStateItem",
    "ensure_database_exists",
    "init_db",
    "redact_database_url",
    "resolve_database_url",
]
