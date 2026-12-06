"""Postgres test plumbing: connection URLs from .env.test, destructive-test guards, cleanup."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
from psycopg import sql
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_harness_service.repositories.postgres.database import PostgresDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Truncating alembic_version would brick the database: the migrator refuses tables that have no
# revision record (tests/pg/test_pg_migrations.py pins that truncate_all keeps the row).
LEDGER_TABLES = frozenset({"alembic_version", "checkpoint_migrations"})
TRUNCATED_SCHEMAS = ("rag", "langgraph")
# Held by every pytest session that uses the test database for its whole lifetime. Postgres tests
# TRUNCATE shared tables, so two pytest processes running at once (parallel builders, a watcher
# plus a manual run) would corrupt each other. Distinct from the migration runner's own lock key.
PG_SESSION_LOCK_KEY = 7_241_000_001
PG_SESSION_LOCK_TIMEOUT = "900s"


class PgTestSettings(BaseSettings):
    # The governed runner does NOT forward shell env vars to pytest: .env.test is the channel.
    model_config = SettingsConfigDict(
        env_prefix="RAG_TEST_",
        env_file=PROJECT_ROOT / ".env.test",
        extra="ignore",
        env_ignore_empty=True,
    )
    database_url: str | None = None  # rag_app -> rag_test (RLS applies)
    admin_database_url: str | None = None  # rag_owner -> rag_test (migrate, TRUNCATE)


@dataclass(frozen=True, slots=True)
class PgUrls:
    # repr=False: a failing test prints its fixtures, and these URLs carry passwords
    app: str = field(repr=False)
    admin: str = field(repr=False)


def assert_safe_test_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.hostname not in LOCAL_HOSTS or not parts.path.lstrip("/").endswith("_test"):
        raise RuntimeError(
            "refusing destructive Postgres tests against a non-local or non-*_test database"
        )


def load_pg_urls() -> PgUrls | None:
    settings = PgTestSettings()
    if not (settings.database_url and settings.admin_database_url):
        return None
    for url in (settings.database_url, settings.admin_database_url):
        assert_safe_test_url(url)
    return PgUrls(app=settings.database_url, admin=settings.admin_database_url)


def truncate_all(admin_url: str) -> None:
    """Empty every rag/langgraph table except the migration ledgers (identity restarted)."""
    assert_safe_test_url(admin_url)
    with psycopg.connect(admin_url, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT schemaname, tablename FROM pg_tables WHERE schemaname = ANY(%s) "
            "AND tablename <> ALL(%s) ORDER BY 1, 2",
            (list(TRUNCATED_SCHEMAS), sorted(LEDGER_TABLES)),
        ).fetchall()
        if not rows:
            return
        tables = sql.SQL(", ").join(sql.Identifier(schema, table) for schema, table in rows)
        conn.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(tables))


@asynccontextmanager
async def open_test_database(app_url: str) -> AsyncIterator[PostgresDatabase]:
    assert_safe_test_url(app_url)
    db = PostgresDatabase(
        app_url, min_size=1, max_size=4, timeout_s=5.0, statement_timeout_ms=15_000, name="rag-test"
    )
    await db.open()
    try:
        yield db
    finally:
        await db.close()
