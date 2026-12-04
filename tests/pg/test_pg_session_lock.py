"""The Postgres test session holds a database-wide advisory lock; parallel runs cannot mix."""

import psycopg
import pytest

from tests.pgtest import PG_SESSION_LOCK_KEY, PgUrls

pytestmark = pytest.mark.postgres


def test_session_holds_the_lock_so_a_second_session_cannot_take_it(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.admin, autocommit=True) as other:
        row = other.execute("SELECT pg_try_advisory_lock(%s)", (PG_SESSION_LOCK_KEY,)).fetchone()
        assert row is not None
        assert row[0] is False  # held by this pytest session's fixture connection


def test_lock_key_differs_from_the_migration_runner_key() -> None:
    from rag_harness_service.migrations import runner

    runner_keys = {
        value
        for name, value in vars(runner).items()
        if "LOCK" in name.upper() and isinstance(value, int)
    }
    assert PG_SESSION_LOCK_KEY not in runner_keys
