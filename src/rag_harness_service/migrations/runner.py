"""Numbered-SQL migration runner (not alembic: no ORM, and downgrades are not trusted).

Connects as the schema OWNER role, serializes concurrent runners on a session advisory lock,
applies each pending sql/NNNN_name.sql in ONE transaction together with its ledger row, and
refuses a changed checksum (never edit an applied migration) or a version this build does not
know. Then it runs the LangGraph checkpointer's own migrations in schema `langgraph` and grants
the runtime role DML on those tables. The app never runs this: it only verifies the version.
"""

import hashlib
import re
from dataclasses import dataclass
from importlib import resources
from typing import Final

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

MIGRATION_LOCK_ID: Final = 7216309115220419413
LEDGER: Final = "rag.schema_migrations"
CHECKPOINT_LEDGER: Final = "langgraph.checkpoint_migrations"
RUNTIME_ROLE: Final = "rag_runtime"
_FILE_RE: Final = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")

_CREATE_LEDGER: Final = """
CREATE SCHEMA IF NOT EXISTS rag;
CREATE TABLE IF NOT EXISTS rag.schema_migrations (
  version integer PRIMARY KEY,
  name text NOT NULL,
  sha256 text NOT NULL,
  applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(Exception):
    """A migration refused to run: drift, unknown version, or a malformed migration set."""


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    sha256: str
    sql: str


@dataclass(frozen=True, slots=True)
class MigrationReport:
    applied: tuple[int, ...]  # applied by THIS run (empty on a dry run)
    pending: tuple[int, ...]  # still to apply (non-empty only on a dry run)
    current_version: int  # highest version in the ledger after the run (0 = none)
    checkpointer_version: int | None  # highest checkpoint_migrations.v, None = not set up
    checkpointer_pending: bool  # the checkpointer has migrations this run did not apply

    @property
    def has_pending(self) -> bool:
        return bool(self.pending) or self.checkpointer_pending


def checkpointer_target_version() -> int:
    return len(PostgresSaver.MIGRATIONS) - 1


def parse_migrations(files: dict[str, str]) -> list[Migration]:
    """Validate a {file name: sql} set: well-formed names, versions exactly 1..N, no duplicates."""
    found: dict[int, Migration] = {}
    for file_name, sql in files.items():
        match = _FILE_RE.fullmatch(file_name)
        if match is None:
            raise MigrationError(f"bad migration file name: {file_name!r}")
        version = int(match.group(1))
        if version in found:
            raise MigrationError(f"duplicate migration version {version}")
        digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
        found[version] = Migration(version, match.group(2), digest, sql)
    expected = list(range(1, len(found) + 1))
    if sorted(found) != expected:
        raise MigrationError(f"migration versions must be exactly 1..{len(found)}: {sorted(found)}")
    return [found[v] for v in expected]


def load_migrations() -> list[Migration]:
    sql_dir = resources.files("rag_harness_service.migrations") / "sql"
    files = {
        entry.name: entry.read_text(encoding="utf-8")
        for entry in sql_dir.iterdir()
        if entry.name.endswith(".sql")
    }
    return parse_migrations(files)


def latest_version() -> int:
    return len(load_migrations())


def _ledger_exists(conn: psycopg.Connection) -> bool:
    row = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (LEDGER,)).fetchone()
    return bool(row and row[0])


def _read_ledger(conn: psycopg.Connection) -> dict[int, tuple[str, str]]:
    if not _ledger_exists(conn):
        return {}
    rows = conn.execute("SELECT version, name, sha256 FROM rag.schema_migrations").fetchall()
    return {version: (name, digest) for version, name, digest in rows}


def _check_ledger(known: list[Migration], applied: dict[int, tuple[str, str]]) -> None:
    by_version = {m.version: m for m in known}
    for version in sorted(applied):
        migration = by_version.get(version)
        if migration is None:
            raise MigrationError(
                f"database has migration {version}, which this build does not know "
                f"(latest known: {len(known)}); refusing to run an older build against it"
            )
        name, digest = applied[version]
        if digest != migration.sha256 or name != migration.name:
            raise MigrationError(
                f"migration {version} ({name}) was edited after it was applied "
                "(checksum or name changed); add a new migration instead"
            )


def _checkpointer_version(conn: psycopg.Connection) -> int | None:
    row = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (CHECKPOINT_LEDGER,)).fetchone()
    if not (row and row[0]):
        return None
    row = conn.execute("SELECT max(v) FROM langgraph.checkpoint_migrations").fetchone()
    return row[0] if row and row[0] is not None else None


def _setup_checkpointer(conninfo: str) -> None:
    with psycopg.connect(
        conninfo,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
        options="-c search_path=langgraph",
    ) as conn:
        PostgresSaver(conn).setup()


def migrate(conninfo: str, *, dry_run: bool = False) -> MigrationReport:
    """Bring the database to the latest schema (or, with dry_run, only report what is pending)."""
    known = load_migrations()
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_ID,))
        try:
            if not dry_run:
                with conn.transaction():
                    conn.execute(_CREATE_LEDGER)
            applied = _read_ledger(conn)
            _check_ledger(known, applied)
            pending = [m for m in known if m.version not in applied]
            if dry_run:
                version = _checkpointer_version(conn)
                return MigrationReport(
                    applied=(),
                    pending=tuple(m.version for m in pending),
                    current_version=max(applied, default=0),
                    checkpointer_version=version,
                    checkpointer_pending=version is None or version < checkpointer_target_version(),
                )
            done: list[int] = []
            for migration in pending:
                with conn.transaction():
                    conn.execute(migration.sql)  # no parameters: multi-statement is legal
                    conn.execute(
                        "INSERT INTO rag.schema_migrations (version, name, sha256) "
                        "VALUES (%s, %s, %s)",
                        (migration.version, migration.name, migration.sha256),
                    )
                done.append(migration.version)
            _setup_checkpointer(conninfo)
            conn.execute(
                f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA langgraph "
                f"TO {RUNTIME_ROLE}"
            )
            return MigrationReport(
                applied=tuple(done),
                pending=(),
                current_version=len(known),
                checkpointer_version=_checkpointer_version(conn),
                checkpointer_pending=False,
            )
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_ID,))
