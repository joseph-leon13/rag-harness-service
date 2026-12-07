"""The migrator's connection plumbing: owner settings, the Alembic engine, the migration lock.

`rag-migrate` connects as the schema OWNER role (MIGRATION_DATABASE_URL plus the
MIGRATION_DATABASE_PASSWORD secret file), never as the app role. Concurrent migrators serialize
on one session advisory lock; the key is the one the former numbered-SQL runner used, so an old
and a new binary exclude each other during a rollout.
"""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

import psycopg
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from rag_harness_service.core.config import secrets_dir_from_env
from rag_harness_service.repositories.postgres.database import build_conninfo

MIGRATION_LOCK_ID: Final = 7216309115220419413
LOCK_POLL_SECONDS: Final = 0.25
LOCK_WARN_SECONDS: Final = 30.0

logger = logging.getLogger(__name__)


class MigrationSettings(BaseSettings):
    """MIGRATION_DATABASE_URL (no password) and the MIGRATION_DATABASE_PASSWORD secret file."""

    model_config = SettingsConfigDict(
        env_prefix="MIGRATION_",
        secrets_dir=secrets_dir_from_env(),
        extra="ignore",
        env_ignore_empty=True,
        # A refused configuration must never print the raw input: pydantic would show the secret
        # file's content (DATABASE_PASSWORD) as a plain string in the validation error.
        hide_input_in_errors=True,
    )

    database_url: str
    database_password: SecretStr | None = None


def migration_conninfo() -> str:
    """The owner conninfo from the environment and secret file. NEVER log the result.

    Raises pydantic's ValidationError when MIGRATION_DATABASE_URL is missing."""
    settings = MigrationSettings()  # type: ignore[call-arg]  # values come from env/secrets
    return build_conninfo(settings.database_url, settings.database_password)


def make_engine(conninfo: str) -> Engine:
    """An unpooled engine over an existing libpq conninfo, on the explicit psycopg 3 driver.

    The `creator` keeps passwords out of URL parsing, and naming the driver means SQLAlchemy's
    default for a bare `postgresql://` URL never decides which library runs."""
    return create_engine(
        "postgresql+psycopg://", creator=lambda: psycopg.connect(conninfo), poolclass=NullPool
    )


@contextmanager
def locked_connection(conninfo: str) -> Iterator[Connection]:
    """Yield an IDLE connection that holds the migration lock for the whole block.

    Idle matters: Alembic treats a connection already inside a transaction as someone else's and
    never commits, so the lock statement is committed before the connection is handed over."""
    engine = make_engine(conninfo)
    try:
        with engine.connect() as connection:
            _acquire(connection)
            try:
                yield connection
            finally:
                _unlock(connection)
    finally:
        engine.dispose()


def _acquire(connection: Connection) -> None:
    """Take the session lock by polling, never by a blocking `pg_advisory_lock`.

    A blocked statement keeps a snapshot, and the checkpointer's `CREATE INDEX CONCURRENTLY`
    steps wait for every older snapshot in the database: the holder would wait for the waiter
    while the waiter waits for the holder, and PostgreSQL cannot see that deadlock. Each poll
    commits, so a waiting migrator holds no snapshot between tries.

    The wait is unbounded (a stuck holder blocks a deploy, as before), so a wedged holder is made
    visible: one warning per LOCK_WARN_SECONDS waited (counted from the poll interval, which keeps
    this independent of the clock)."""
    waited = 0.0
    next_warning = LOCK_WARN_SECONDS
    while True:
        result = connection.execute(
            text("SELECT pg_try_advisory_lock(:key)"), {"key": MIGRATION_LOCK_ID}
        )
        got = bool(result.scalar())
        connection.commit()
        if got:
            return
        time.sleep(LOCK_POLL_SECONDS)
        waited += LOCK_POLL_SECONDS
        if waited >= next_warning:
            logger.warning(
                "still waiting for the migration lock (id %s) after %.0f s; "
                "another migrator may be running or stuck",
                MIGRATION_LOCK_ID,
                waited,
            )
            next_warning += LOCK_WARN_SECONDS


def _unlock(connection: Connection) -> None:
    try:
        connection.rollback()  # a failed revision may have left the transaction aborted
        connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": MIGRATION_LOCK_ID})
        connection.commit()
    except SQLAlchemyError:
        # The session lock dies with the connection, which closes right after this; do not mask
        # the error that brought us here.
        logger.warning("could not release the migration lock explicitly; the session end will")
