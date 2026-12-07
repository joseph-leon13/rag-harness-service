"""One-way adoption of a database migrated by the former numbered-SQL runner.

REMOVABLE: delete this module and the hook in `runner.migrate` once no database migrated by that
runner remains; a legacy ledger then turns back into a refusal (`runner.check_state`).

The former runner recorded each applied file in `rag.schema_migrations(version, name, sha256,
applied_at)`. A database is adopted only when that ledger is EXACTLY the first N known rows (same
versions, names and checksums, N = 1 or 2) and the schema looks like what those rows built (the
relations of schema `rag` and the sweep function's signature; the full catalog equality with the
golden is proven by tests, not re-checked at runtime). Then, still under the migration lock:

1. stamp Alembic at the matching revision (`rag.alembic_version`), committed;
2. drop the legacy ledger, committed.

A crash between the steps leaves both records; the next run verifies again, sees the stamp already
there, and finishes by dropping the ledger. Nothing else is touched: no table or row of user data
is ever written or deleted.
"""

from dataclasses import dataclass
from typing import Final

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, text

from rag_harness_service.migrations.versioning import MigrationError

LEGACY_LEDGER: Final = "rag.schema_migrations"
VERSION_TABLE: Final = "rag.alembic_version"


@dataclass(frozen=True, slots=True)
class LegacyMigration:
    version: int
    name: str
    sha256: str  # of the SQL file as the former runner hashed it (UTF-8 bytes)


# The only two files the former runner ever shipped.
KNOWN_LEGACY: Final = (
    LegacyMigration(1, "init", "46081888ec876959982cc862e714d248f71e98c54c184159ee4b1e5ea06fd3ec"),
    LegacyMigration(
        2,
        "harden_stale_sweep",
        "df550a6a1f18b08be019126996824dafeb065f7f0d0fd78b934ce0c85d80590b",
    ),
)

LEDGER_COLUMNS: Final = frozenset({"version", "name", "sha256", "applied_at"})
# Relations (tables and sequences) the two files created in schema rag, ledgers excluded.
EXPECTED_RELATIONS: Final = frozenset(
    {
        "chunks",
        "documents",
        "episodes",
        "episodes_seq_seq",
        "eval_examples",
        "eval_examples_seq_seq",
        "feature_flags",
        "feedback",
        "feedback_seq_seq",
        "ingest_jobs",
        "traces",
    }
)
# Functions in schema rag after N files, as `name(identity arguments)`.
EXPECTED_FUNCTIONS: Final = {
    1: frozenset({"fail_stale_ingest_jobs(p_lease_seconds double precision, p_error text)"}),
    2: frozenset({"fail_stale_ingest_jobs(p_lease_seconds double precision)"}),
}
_LEDGER_RELATIONS: Final = frozenset({"schema_migrations", "alembic_version"})


def revision_for(version: int) -> str:
    return f"{version:04d}"


def verify_legacy_ledger(connection: Connection) -> int:
    """Return N when the ledger and the schema are exactly what N known files built; else raise.

    Read-only. The caller ends the transaction."""
    columns = set(
        connection.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'rag' AND table_name = 'schema_migrations'"
            )
        ).scalars()
    )
    if columns != LEDGER_COLUMNS:
        raise MigrationError(
            f"{LEGACY_LEDGER} does not have the former runner's columns; refusing to guess"
        )
    rows = [
        (int(version), name, sha256)
        for version, name, sha256 in connection.execute(
            text(f"SELECT version, name, sha256 FROM {LEGACY_LEDGER} ORDER BY version")
        )
    ]
    if not rows:
        raise MigrationError(f"{LEGACY_LEDGER} has no rows; refusing to guess what it built")
    known = [(m.version, m.name, m.sha256) for m in KNOWN_LEGACY]
    if len(rows) > len(known) or rows != known[: len(rows)]:
        raise MigrationError(
            f"{LEGACY_LEDGER} is not exactly the first known migrations (a gap, an unknown "
            "version, or a changed name or checksum); refusing to adopt"
        )
    adopted = len(rows)
    _verify_schema(connection, adopted)
    return adopted


def _verify_schema(connection: Connection, adopted: int) -> None:
    relations = set(
        connection.execute(
            text(
                "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = 'rag' AND c.relkind IN ('r', 'p', 'v', 'm', 'f', 'S')"
            )
        ).scalars()
    )
    found = relations - _LEDGER_RELATIONS
    if found != EXPECTED_RELATIONS:
        raise MigrationError(
            "schema rag does not match what the recorded migrations built (missing: "
            f"{sorted(EXPECTED_RELATIONS - found)}, extra: {sorted(found - EXPECTED_RELATIONS)}); "
            "refusing to adopt"
        )
    functions = set(
        connection.execute(
            text(
                "SELECT p.proname || '(' || pg_get_function_identity_arguments(p.oid) || ')' "
                "FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
                "WHERE n.nspname = 'rag'"
            )
        ).scalars()
    )
    if functions != EXPECTED_FUNCTIONS[adopted]:
        raise MigrationError(
            f"the functions in schema rag do not match migration {adopted}: {sorted(functions)}; "
            "refusing to adopt"
        )


def stamp_revision(connection: Connection, config: Config, adopted: int) -> None:
    """Record the matching Alembic revision, committed. A no-op when it is already recorded."""
    revision = revision_for(adopted)
    recorded = _recorded_revisions(connection)
    if recorded == [revision]:
        return
    command.stamp(config, revision)
    connection.commit()


def drop_legacy_ledger(connection: Connection, adopted: int) -> None:
    """Drop the old ledger, committed, but only once the stamp is visibly in place."""
    if _recorded_revisions(connection) != [revision_for(adopted)]:
        connection.rollback()
        raise MigrationError("refusing to drop the legacy ledger before the revision is stamped")
    connection.execute(text(f"DROP TABLE {LEGACY_LEDGER}"))
    connection.commit()


def adopt(connection: Connection, config: Config, adopted: int) -> None:
    """Stamp, then drop the ledger (two commits; a crash between them heals on the next run)."""
    stamp_revision(connection, config, adopted)
    drop_legacy_ledger(connection, adopted)


def _recorded_revisions(connection: Connection) -> list[str]:
    exists = connection.execute(
        text("SELECT to_regclass(:name) IS NOT NULL"), {"name": VERSION_TABLE}
    )
    if not exists.scalar():
        connection.rollback()
        return []
    rows = list(
        connection.execute(text(f"SELECT version_num FROM {VERSION_TABLE} ORDER BY 1")).scalars()
    )
    connection.rollback()
    return rows
