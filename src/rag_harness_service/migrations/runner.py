"""The migrator: Alembic revisions under one lock, then the LangGraph tables and the grants.

`migrate` runs as the schema OWNER role. It takes the migration advisory lock, refuses a wrong
role or a database it cannot classify, adopts a verified legacy database (adoption.py, removable),
creates schema `rag` if missing, upgrades through
`alembic.command.upgrade` (one transaction per revision, together with its version row), runs the
LangGraph checkpointer's own setup in schema `langgraph` (library-owned, outside Alembic), and
grants the runtime role what it needs on the tables Alembic does not own. The app never runs
this: it only verifies the version.
"""

from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import psycopg
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.util.exc import CommandError
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from sqlalchemy import Connection, text

from rag_harness_service import migrations
from rag_harness_service.migrations import adoption
from rag_harness_service.migrations.connection import MIGRATION_LOCK_ID, locked_connection
from rag_harness_service.migrations.versioning import MigrationError, latest_version

__all__ = [
    "MIGRATION_LOCK_ID",
    "MigrationError",
    "MigrationReport",
    "alembic_config",
    "checkpointer_target_version",
    "latest_version",
    "migrate",
]

CHECKPOINT_LEDGER: Final = "langgraph.checkpoint_migrations"
RUNTIME_ROLE: Final = "rag_runtime"
LEGACY_LEDGER: Final = "rag.schema_migrations"
VERSION_TABLE: Final = "rag.alembic_version"


@dataclass(frozen=True, slots=True)
class MigrationReport:
    applied: tuple[int, ...]  # revisions applied by THIS run (empty on a dry run)
    pending: tuple[int, ...]  # revisions still to apply (non-empty only on a dry run)
    current_version: int  # the recorded revision after the run (0 = none)
    checkpointer_version: int | None  # highest checkpoint_migrations.v, None = not set up
    checkpointer_pending: bool  # the checkpointer has migrations this run did not apply
    legacy_adopted: bool = False  # this run adopted a database migrated by the former runner
    legacy_adoption_pending: bool = False  # dry run: such a database would be adopted

    @property
    def has_pending(self) -> bool:
        return bool(self.pending) or self.checkpointer_pending or self.legacy_adoption_pending


@dataclass(frozen=True, slots=True)
class DatabaseState:
    """What the migrator found in the database, before it changes anything."""

    revisions: tuple[str, ...]  # rows of rag.alembic_version
    legacy_ledger: bool  # rag.schema_migrations exists (the former numbered-SQL runner)
    has_tables: bool  # tables in schema rag other than the version table


def checkpointer_target_version() -> int:
    return len(PostgresSaver.MIGRATIONS) - 1


def alembic_config(connection: Connection) -> Config:
    """Programmatic Alembic config over the supplied locked connection (no alembic.ini).

    A module-level function so tests can wrap it to add `version_locations`."""
    config = Config()
    location = str(Path(migrations.__file__).parent).replace("%", "%%")  # ConfigParser escaping
    config.set_main_option("script_location", location)
    config.set_main_option("path_separator", "os")
    config.attributes["connection"] = connection
    return config


def check_state(state: DatabaseState, known: Collection[str]) -> str | None:
    """Pure decision: the revision to upgrade from (None = fresh), or a refusal."""
    if state.legacy_ledger:
        raise MigrationError(
            f"{LEGACY_LEDGER} exists: this database was migrated by the former numbered-SQL "
            "runner and this build does not adopt it; recreate the database (schemas rag and "
            "langgraph) and run rag-migrate again"
        )
    if len(state.revisions) > 1:
        raise MigrationError(
            f"{VERSION_TABLE} has {len(state.revisions)} rows (branched history); refusing to guess"
        )
    if not state.revisions:
        if state.has_tables:
            raise MigrationError(
                "schema rag has tables without a revision record; refusing to guess"
            )
        return None
    (revision,) = state.revisions
    if revision not in known:
        raise MigrationError(
            f"database has revision {revision}, which this build does not know; "
            "refusing to run an older build against it"
        )
    return revision


def _ordinal(revision: str | None) -> int:
    if revision is None:
        return 0
    if not revision.isdecimal():
        raise MigrationError(f"revision {revision!r} is not a numbered revision")
    return int(revision)


def _resolve_target(script: ScriptDirectory, target: str) -> int:
    known = {s.revision for s in script.walk_revisions()}
    if target == "head":
        try:
            head = script.get_current_head()
        except CommandError as exc:
            raise MigrationError(f"revision history is not linear: {exc}") from exc
        if head is None:
            raise MigrationError("this build has no revisions")
        return _ordinal(head)
    if target not in known:
        raise MigrationError(f"unknown target revision {target!r}")
    return _ordinal(target)


def _scalar_bool(connection: Connection, statement: str, **params: str) -> bool:
    return bool(connection.execute(text(statement), params).scalar())


def _read_state(connection: Connection) -> DatabaseState:
    row = connection.execute(
        text(
            "SELECT pg_has_role(current_user, to_regrole(:runtime), 'MEMBER') AS is_runtime, "
            "to_regclass(:legacy) IS NOT NULL AS legacy, "
            "to_regclass(:version) IS NOT NULL AS has_version_table"
        ),
        {"runtime": RUNTIME_ROLE, "legacy": LEGACY_LEDGER, "version": VERSION_TABLE},
    ).one()
    if row.is_runtime:  # NULL (no such role) is falsy
        raise MigrationError(
            f"connected as a member of {RUNTIME_ROLE}: run the migrator as the schema owner "
            "role, never as the app role"
        )
    revisions: tuple[str, ...] = ()
    if row.has_version_table:
        revisions = tuple(
            connection.execute(
                text(f"SELECT version_num FROM {VERSION_TABLE} ORDER BY 1")
            ).scalars()
        )
    has_tables = _scalar_bool(
        connection,
        "SELECT EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'rag' AND c.relkind IN ('r', 'p', 'v', 'm', 'f') "
        "AND c.relname <> 'alembic_version')",
    )
    connection.rollback()  # hand Alembic an idle connection
    return DatabaseState(revisions, bool(row.legacy), has_tables)


def _checkpointer_version(connection: Connection) -> int | None:
    if not _scalar_bool(
        connection, "SELECT to_regclass(:name) IS NOT NULL", name=CHECKPOINT_LEDGER
    ):
        return None
    value = connection.execute(text("SELECT max(v) FROM langgraph.checkpoint_migrations")).scalar()
    return None if value is None else int(value)


def _setup_checkpointer(conninfo: str) -> None:
    with psycopg.connect(
        conninfo,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
        options="-c search_path=langgraph",
    ) as conn:
        PostgresSaver(conn).setup()


def _set_exact_ledger_grants(connection: Connection) -> None:
    """Make the two ledgers' runtime privileges EXACT, so a stray grant cannot persist.

    The app only READS both version ledgers (startup.verify_database, the checkpointer's version
    check). Only the migrator, as owner, writes them: a runtime-side write to
    checkpoint_migrations could fake the checkpointer version and make a later setup() skip
    steps. REVOKE ALL on a table also removes column-level privileges."""
    app_role = connection.execute(text("SELECT to_regrole('rag_app') IS NOT NULL")).scalar()
    grantees = f"PUBLIC, {RUNTIME_ROLE}" + (", rag_app" if app_role else "")
    connection.execute(text(f"REVOKE ALL ON {VERSION_TABLE} FROM {grantees}"))
    connection.execute(text(f"GRANT SELECT ON {VERSION_TABLE} TO {RUNTIME_ROLE}"))
    connection.execute(text(f"REVOKE ALL ON {CHECKPOINT_LEDGER} FROM {grantees}"))
    connection.execute(text(f"GRANT SELECT ON {CHECKPOINT_LEDGER} TO {RUNTIME_ROLE}"))


def _verify_legacy(connection: Connection, state: DatabaseState) -> int:
    """The hook into adoption: N when a legacy ledger exists and verifies, 0 when there is none.

    Raises MigrationError for a ledger that does not verify, or one that disagrees with a recorded
    revision (a crash after stamping leaves both, at the same revision). Deleting adoption.py
    and this function turns a legacy ledger back into check_state's refusal."""
    if not state.legacy_ledger:
        return 0
    adopted = adoption.verify_legacy_ledger(connection)
    connection.rollback()
    expected = (adoption.revision_for(adopted),)
    if state.revisions not in ((), expected):
        raise MigrationError(
            f"{LEGACY_LEDGER} lists {adopted} migration(s) but {VERSION_TABLE} records "
            f"{list(state.revisions)}; refusing to guess"
        )
    return adopted


def migrate(conninfo: str, *, dry_run: bool = False, target: str = "head") -> MigrationReport:
    """Bring the database to `target` (default: the latest) or, with dry_run, only report."""
    with locked_connection(conninfo) as connection:
        config = alembic_config(connection)
        script = ScriptDirectory.from_config(config)
        target_ordinal = _resolve_target(script, target)
        state = _read_state(connection)
        known = {s.revision for s in script.walk_revisions()}
        legacy_version = _verify_legacy(connection, state)
        if legacy_version:  # verified: judge the database as the revision it is adopted at
            state = replace(
                state, legacy_ledger=False, revisions=(adoption.revision_for(legacy_version),)
            )
        current = _ordinal(check_state(state, known))
        if dry_run:
            version = _checkpointer_version(connection)
            connection.rollback()
            return MigrationReport(
                applied=(),
                pending=tuple(range(current + 1, target_ordinal + 1)),
                current_version=current,
                checkpointer_version=version,
                checkpointer_pending=version is None or version < checkpointer_target_version(),
                legacy_adoption_pending=bool(legacy_version),
            )
        connection.execute(text("CREATE SCHEMA IF NOT EXISTS rag"))
        connection.commit()
        if legacy_version:
            adoption.adopt(connection, config, legacy_version)
        if target_ordinal > current:
            command.upgrade(config, target)
        connection.commit()
        _setup_checkpointer(conninfo)
        connection.execute(
            text(
                f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA langgraph "
                f"TO {RUNTIME_ROLE}"
            )
        )
        _set_exact_ledger_grants(connection)
        connection.commit()
        recorded = connection.execute(
            text(f"SELECT max(version_num) FROM {VERSION_TABLE}")
        ).scalar()
        new = _ordinal(recorded)
        report = MigrationReport(
            applied=tuple(range(current + 1, new + 1)),
            pending=(),
            current_version=new,
            checkpointer_version=_checkpointer_version(connection),
            checkpointer_pending=False,
            legacy_adopted=bool(legacy_version),
        )
        connection.rollback()
        return report
