"""Alembic environment: runs revisions on a connection the caller supplies.

The migrator (and the authoring commands) hand over a connection that already holds the
migration lock and is idle, through `config.attributes["connection"]`. This module never opens
a connection of its own and has no offline (`--sql`) mode: a branch that nothing tests is a
branch that rots, so it refuses instead.

Only schema `rag` is Alembic's. Schema `langgraph` belongs to the checkpointer library, which
creates and versions its own tables (some of its steps need autocommit), so it is excluded.
"""

from alembic import context

OWNED_SCHEMA = "rag"
config = context.config


def include_name(name: str | None, type_: str, parent_names: dict) -> bool:
    if type_ == "schema":
        return name == OWNED_SCHEMA
    return True


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is None:
        raise RuntimeError("no connection supplied: run migrations through rag-migrate")
    context.configure(
        connection=connection,
        target_metadata=None,
        include_schemas=True,
        include_name=include_name,
        version_table_schema=OWNED_SCHEMA,
        transaction_per_migration=True,
    )
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    raise RuntimeError("offline (--sql) migrations are not supported")
run_migrations_online()
