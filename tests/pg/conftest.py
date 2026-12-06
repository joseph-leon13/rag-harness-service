"""Fixtures for the Postgres tests that destroy and rebuild the schema."""

from collections.abc import Iterator

import pytest

from tests.pgcatalog import drop_owned_schemas
from tests.pgtest import PgUrls


@pytest.fixture
def pg_rebuilt(pg_migrated: PgUrls) -> Iterator[PgUrls]:
    """Start the test passed an EMPTY database; afterwards restore the fully migrated one.

    Safe because `pg_migrated` holds the database-wide advisory lock for the whole session and
    every destructive helper refuses a non-local or non-*_test URL. Each use costs one full
    migration, so group assertions per rebuild.
    """
    from rag_harness_service.migrations.runner import migrate

    drop_owned_schemas(pg_migrated.admin)
    try:
        yield pg_migrated
    finally:
        drop_owned_schemas(pg_migrated.admin)
        migrate(pg_migrated.admin)
