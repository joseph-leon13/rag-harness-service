"""Root test fixtures: hermetic environment and default settings."""

from collections.abc import AsyncIterator, Iterator

import pytest

from rag_harness_service.core.config import Settings
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from tests.fakes import make_settings
from tests.pgtest import (
    PG_SESSION_LOCK_KEY,
    PG_SESSION_LOCK_TIMEOUT,
    PgUrls,
    load_pg_urls,
    open_test_database,
    truncate_all,
)

AWS_ENV_VARS = (
    "AWS_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    for name in AWS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture(scope="session")
def pg_urls() -> PgUrls:
    urls = load_pg_urls()
    if urls is None:
        pytest.skip(
            "Postgres tests need RAG_TEST_DATABASE_URL and RAG_TEST_ADMIN_DATABASE_URL "
            "(environment or .env.test; run scripts/make_dev_secrets.py)"
        )
    return urls


@pytest.fixture(scope="session")
def pg_migrated(pg_urls: PgUrls) -> Iterator[PgUrls]:  # sync: no event-loop scope issues
    """Migrate the test database and hold a database-wide advisory lock for the whole session.

    Tests truncate shared tables, so concurrent pytest sessions must queue rather than interleave.
    The lock lives on a dedicated connection and is released when the session ends (or crashes).
    """
    import psycopg

    from rag_harness_service.migrations.runner import migrate

    with psycopg.connect(pg_urls.admin, autocommit=True) as lock_conn:
        lock_conn.execute(f"SET lock_timeout = '{PG_SESSION_LOCK_TIMEOUT}'")
        lock_conn.execute("SELECT pg_advisory_lock(%s)", (PG_SESSION_LOCK_KEY,))
        migrate(pg_urls.admin)
        yield pg_urls


@pytest.fixture
def pg_clean(pg_migrated: PgUrls) -> PgUrls:
    truncate_all(pg_migrated.admin)
    return pg_migrated


@pytest.fixture
async def pg_db(pg_clean: PgUrls) -> AsyncIterator[PostgresDatabase]:
    # the pool is per test: pytest-asyncio runs a fresh loop per function and pools bind to it
    async with open_test_database(pg_clean.app) as db:
        yield db
