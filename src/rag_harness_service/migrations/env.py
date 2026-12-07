"""Alembic environment: runs revisions on a connection the caller supplies.

The migrator (and the tests) hand over a connection that already holds the migration lock and
is idle, through `config.attributes["connection"]`. The raw `alembic` command line (authoring:
`revision`, `check`, `current`) supplies none, so this module then builds one from the same
MIGRATION_* settings through `locked_connection`, which takes the same lock. There is no offline
(`--sql`) mode: a branch that nothing tests is a branch that rots, so it refuses instead.

Only schema `rag` is Alembic's. Schema `langgraph` belongs to the checkpointer library, which
creates and versions its own tables (some of its steps need autocommit), so it is excluded.
"""

from alembic import context
from pydantic import ValidationError
from sqlalchemy import Connection, text

from rag_harness_service.migrations import connection as migration_connection
from rag_harness_service.migrations import schema

OWNED_SCHEMA = "rag"
config = context.config


def include_name(name: str | None, type_: str, parent_names: dict) -> bool:
    if type_ == "schema":
        return name == OWNED_SCHEMA
    return True


def run_revisions(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=schema.metadata,
        include_schemas=True,
        include_name=include_name,
        compare_type=True,
        compare_server_default=True,
        version_table_schema=OWNED_SCHEMA,
        transaction_per_migration=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    supplied = config.attributes.get("connection")
    if supplied is not None:
        run_revisions(supplied)
        return
    try:
        conninfo = migration_connection.migration_conninfo()
    except ValidationError:
        raise RuntimeError(
            "no connection supplied and MIGRATION_DATABASE_URL is not set: run migrations "
            "through rag-migrate, or set the MIGRATION_* settings for authoring commands"
        ) from None  # never chain: the validation error can carry the settings input
    with migration_connection.locked_connection(conninfo) as connection:
        # Authoring commands only read. Alembic does not tell env.py reliably which command runs
        # (config.cmd_opts exists only under the CLI), so the connection is made read-only
        # instead: a raw `alembic upgrade|stamp|downgrade` fails on its first write rather than
        # bypassing the migrator's state checks, adoption and LangGraph step.
        connection.execute(text("SET default_transaction_read_only = on"))
        connection.commit()
        run_revisions(connection)


if context.is_offline_mode():
    raise RuntimeError("offline (--sql) migrations are not supported")
run_migrations_online()
