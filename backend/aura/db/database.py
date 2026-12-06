"""PostgreSQL connection, database creation, and schema initialization."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
from dotenv import dotenv_values
from psycopg import sql
from psycopg.rows import dict_row

from aura.config import settings

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class DatabaseError(RuntimeError):
    """Base error for PostgreSQL persistence failures."""


class DatabaseConnectionError(DatabaseError):
    """Raised when connecting to or initializing PostgreSQL fails."""


class StateNotFoundError(DatabaseError):
    """Raised when a requested state item does not exist."""


def redact_database_url(database_url: str) -> str:
    """Return a PostgreSQL URL with any password replaced by '***'."""
    try:
        parts = urlsplit(database_url)
    except ValueError:
        return "<invalid-database-url>"
    if parts.password is None:
        return database_url
    username = parts.username or ""
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port is not None else ""
    auth = f"{username}:***@" if username else "***@"
    return urlunsplit((parts.scheme, f"{auth}{host}{port}", parts.path, parts.query, parts.fragment))


def _redact_error_text(exc: Exception, database_url: str) -> str:
    text = str(exc).strip()
    try:
        password = urlsplit(database_url).password
    except ValueError:
        password = None
    if password:
        text = text.replace(password, "***")
    return text


def _read_dotenv_fallback() -> dict[str, str]:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return {}
    return {k: v for k, v in dotenv_values(env_path).items() if v is not None}


def resolve_database_url(database_url: str | None = None, *, use_test_db: bool = False) -> str:
    """Resolve DATABASE_URL (or TEST_DATABASE_URL / derived aura_test URL)."""
    if database_url:
        return database_url

    dotenv_map = _read_dotenv_fallback()
    if use_test_db:
        test_url = (
            os.environ.get("TEST_DATABASE_URL")
            or settings.test_database_url
            or dotenv_map.get("TEST_DATABASE_URL")
        )
        if test_url:
            return test_url
        base_url = (
            os.environ.get("DATABASE_URL")
            or dotenv_map.get("DATABASE_URL")
            or settings.database_url
        )
        return _replace_db_name(base_url, "aura_test")

    return (
        os.environ.get("DATABASE_URL")
        or dotenv_map.get("DATABASE_URL")
        or settings.database_url
    )


def _extract_db_name(database_url: str) -> str:
    parts = urlsplit(database_url)
    if parts.scheme not in {"postgresql", "postgres"}:
        raise DatabaseConnectionError(
            f"Unsupported database scheme in {redact_database_url(database_url)}; PostgreSQL is required."
        )
    db_name = parts.path.lstrip("/")
    if not db_name or not _DB_NAME_RE.match(db_name):
        raise DatabaseConnectionError(
            f"Invalid PostgreSQL database name in {redact_database_url(database_url)}."
        )
    return db_name


def _replace_db_name(database_url: str, target_db: str) -> str:
    parts = urlsplit(database_url)
    return urlunsplit((parts.scheme, parts.netloc, f"/{target_db}", parts.query, parts.fragment))


def ensure_database_exists(database_url: str, *, connect_timeout: int = 5) -> bool:
    """Create the target PostgreSQL database if missing; never drops an existing database."""
    db_name = _extract_db_name(database_url)
    maintenance_url = _replace_db_name(database_url, "postgres")
    try:
        with psycopg.connect(maintenance_url, autocommit=True, connect_timeout=connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
                if cur.fetchone() is not None:
                    return False
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
                return True
    except psycopg.Error as exc:
        detail = _redact_error_text(exc, maintenance_url)
        raise DatabaseConnectionError(
            f"Failed to ensure PostgreSQL database '{db_name}' exists ({redact_database_url(database_url)}): {detail}"
        ) from exc


def init_db(database_url: str | None = None, *, use_test_db: bool = False) -> None:
    """Ensure the target database exists and apply idempotent schema migrations."""
    db = Database(database_url=database_url, use_test_db=use_test_db)
    db.initialize()


class Database:
    """PostgreSQL connection and transaction manager with credential redaction."""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        use_test_db: bool = False,
        connect_timeout: int = 5,
    ) -> None:
        self._database_url = resolve_database_url(database_url, use_test_db=use_test_db)
        self._connect_timeout = connect_timeout
        _extract_db_name(self._database_url)

    @property
    def safe_url(self) -> str:
        return redact_database_url(self._database_url)

    def connect(self) -> psycopg.Connection[dict[str, object]]:
        """Open a new PostgreSQL connection using dict rows."""
        try:
            return psycopg.connect(
                self._database_url,
                row_factory=dict_row,
                connect_timeout=self._connect_timeout,
            )
        except psycopg.Error as exc:
            detail = _redact_error_text(exc, self._database_url)
            raise DatabaseConnectionError(
                f"Could not connect to PostgreSQL ({self.safe_url}): {detail}"
            ) from exc

    @contextmanager
    def transaction(self) -> Iterator[psycopg.Connection[dict[str, object]]]:
        """Yield a PostgreSQL connection inside an atomic transaction."""
        conn = self.connect()
        try:
            with conn.transaction():
                yield conn
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            detail = _redact_error_text(exc, self._database_url)
            raise DatabaseError(f"PostgreSQL transaction failed ({self.safe_url}): {detail}") from exc
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create the database if needed and apply schema.sql inside a transaction."""
        ensure_database_exists(self._database_url, connect_timeout=self._connect_timeout)
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.transaction() as conn:
            conn.execute(ddl)

    def check_connection(self) -> bool:
        """Verify PostgreSQL connectivity with a simple SELECT 1."""
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
        except psycopg.Error as exc:
            detail = _redact_error_text(exc, self._database_url)
            raise DatabaseConnectionError(
                f"PostgreSQL health check failed ({self.safe_url}): {detail}"
            ) from exc
        finally:
            conn.close()
