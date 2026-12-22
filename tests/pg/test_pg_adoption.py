"""S2b: one-way adoption of a database migrated by the former numbered-SQL runner (U9, U10, E3).

The legacy state is fabricated by hand: build with Alembic, drop the version table, create the
former runner's ledger table and insert its rows. The former runner itself is gone. Reuse of the
state is sound because the golden was first proven equal to what that runner produced.
Destructive: every test drops schemas rag and langgraph (pg_rebuilt restores them afterwards).
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest

from rag_harness_service.migrations import adoption, cli
from rag_harness_service.migrations import connection as connection_module
from rag_harness_service.migrations.connection import MIGRATION_LOCK_ID
from rag_harness_service.migrations.runner import MigrationError, MigrationReport, migrate
from tests.pgcatalog import diff_snapshots, snapshot
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "schema" / "schema_0006.json"
# Typed in, not imported: the constants in adoption.py are checked against these.
ROW_1 = (1, "init", "46081888ec876959982cc862e714d248f71e98c54c184159ee4b1e5ea06fd3ec")
ROW_2 = (
    2,
    "harden_stale_sweep",
    "df550a6a1f18b08be019126996824dafeb065f7f0d0fd78b934ce0c85d80590b",
)
ADOPTED_FACT = "adopted a database migrated by the former runner"


def fabricate_legacy(
    admin_url: str,
    rows: tuple[tuple[int, str, str], ...] = (ROW_1, ROW_2),
    *,
    built_to: str = "0002",
    keep_version_table: bool = False,
) -> None:
    """A database as the former runner left it: tables, a user row, the old ledger."""
    migrate(admin_url, target=built_to)
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute("INSERT INTO rag.feature_flags (name, enabled) VALUES ('adopt-probe', true)")
        if not keep_version_table:
            conn.execute("DROP TABLE rag.alembic_version")
        conn.execute(
            "CREATE TABLE rag.schema_migrations (version integer PRIMARY KEY, name text NOT NULL, "
            "sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        for row in rows:
            conn.execute(
                "INSERT INTO rag.schema_migrations (version, name, sha256) VALUES (%s, %s, %s)", row
            )
        conn.execute("GRANT SELECT ON rag.schema_migrations TO rag_runtime")


def database_facts(admin_url: str) -> dict[str, Any]:
    """Everything adoption may or may not touch, for before/after comparison."""
    with psycopg.connect(admin_url) as conn:
        ledger = conn.execute("SELECT to_regclass('rag.schema_migrations') IS NOT NULL").fetchone()
        versions = conn.execute("SELECT to_regclass('rag.alembic_version') IS NOT NULL").fetchone()
        ledger_rows = (
            conn.execute(
                "SELECT version, name, sha256 FROM rag.schema_migrations ORDER BY version"
            ).fetchall()
            if ledger and ledger[0]
            else None
        )
        revisions = (
            conn.execute("SELECT version_num FROM rag.alembic_version ORDER BY 1").fetchall()
            if versions and versions[0]
            else None
        )
        flags = conn.execute("SELECT name, enabled FROM rag.feature_flags ORDER BY 1").fetchall()
        return {
            "ledger_rows": ledger_rows,
            "revisions": revisions,
            "flags": flags,
            "snapshot": snapshot(conn),
        }


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def assert_golden(admin_url: str) -> None:
    with psycopg.connect(admin_url) as conn:
        actual = snapshot(conn)
    lines = diff_snapshots(load_golden(), actual)
    assert not lines, "adopted database differs from the golden:\n" + "\n".join(lines[:20])


def assert_adopted(admin_url: str, revision: str = "0006") -> None:
    facts = database_facts(admin_url)
    assert facts["ledger_rows"] is None  # the legacy ledger is gone
    assert facts["revisions"] == [(revision,)]
    assert facts["flags"] == [("adopt-probe", True)]  # user data untouched


# --- the constants ---


def test_the_embedded_checksums_are_the_ones_the_former_runner_recorded() -> None:
    assert [(m.version, m.name, m.sha256) for m in adoption.KNOWN_LEGACY] == [ROW_1, ROW_2]


# --- E3 / U9: the happy paths ---


def test_a_fully_migrated_legacy_database_is_adopted_and_equals_a_fresh_build(  # E3
    pg_rebuilt: PgUrls,
) -> None:
    fabricate_legacy(pg_rebuilt.admin)

    report = migrate(pg_rebuilt.admin)

    assert report.legacy_adopted and not report.legacy_adoption_pending
    assert (report.applied, report.current_version, report.pending) == ((3, 4, 5, 6), 6, ())
    assert_adopted(pg_rebuilt.admin)
    assert_golden(pg_rebuilt.admin)
    again = migrate(pg_rebuilt.admin)
    assert again.applied == () and not again.legacy_adopted


def test_a_legacy_database_with_only_version_one_is_adopted_then_upgraded(  # E3 variant
    pg_rebuilt: PgUrls,
) -> None:
    fabricate_legacy(pg_rebuilt.admin, (ROW_1,), built_to="0001")

    report = migrate(pg_rebuilt.admin)  # head

    assert report.legacy_adopted
    assert (report.applied, report.current_version) == ((2, 3, 4, 5, 6), 6)
    assert_adopted(pg_rebuilt.admin)
    assert_golden(pg_rebuilt.admin)


def test_adopted_database_grants_the_runtime_role_the_version_table_read_only(
    pg_rebuilt: PgUrls,
) -> None:
    fabricate_legacy(pg_rebuilt.admin)
    migrate(pg_rebuilt.admin)

    with psycopg.connect(pg_rebuilt.app, autocommit=True) as app:
        assert app.execute("SELECT version_num FROM rag.alembic_version").fetchall() == [("0006",)]
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            app.execute("DELETE FROM rag.alembic_version")


# --- U10: refusals leave the ledger and the tables untouched ---


def stray_table(conn: psycopg.Connection) -> None:
    conn.execute("CREATE TABLE rag.stray (id integer)")


def stray_function(conn: psycopg.Connection) -> None:
    conn.execute("CREATE FUNCTION rag.stray() RETURNS integer LANGUAGE sql AS 'SELECT 1'")


def missing_table(conn: psycopg.Connection) -> None:
    conn.execute("DROP TABLE rag.traces")


def old_sweep_function(conn: psycopg.Connection) -> None:
    """Recorded as 0002 but the schema still has the 0001 sweep: the ledger lies."""
    conn.execute("DROP FUNCTION rag.fail_stale_ingest_jobs(double precision)")
    conn.execute(
        "CREATE FUNCTION rag.fail_stale_ingest_jobs(p_lease_seconds double precision, "
        "p_error text) RETURNS integer LANGUAGE sql AS 'SELECT 0'"
    )


REFUSED_LEDGERS = {
    "changed_checksum": ((ROW_1[0], ROW_1[1], "0" * 64), ROW_2),
    "changed_name": (ROW_1, (2, "renamed", ROW_2[2])),
    "gap": (ROW_2,),
    "missing_row_empty": (),
    "unknown_third_version": (ROW_1, ROW_2, (3, "later", "f" * 64)),
    "reordered_names": ((1, ROW_2[1], ROW_2[2]), (2, ROW_1[1], ROW_1[2])),
    "checksum_of_the_wrong_row": ((1, ROW_1[1], ROW_2[2]), (2, ROW_2[1], ROW_1[2])),
}


@pytest.mark.parametrize("case", sorted(REFUSED_LEDGERS))
def test_a_ledger_that_is_not_exactly_the_known_rows_is_refused_and_left_alone(  # U10
    pg_rebuilt: PgUrls,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    fabricate_legacy(pg_rebuilt.admin, REFUSED_LEDGERS[case])
    before = database_facts(pg_rebuilt.admin)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_rebuilt.admin)

    with pytest.raises(MigrationError, match="refus"):
        migrate(pg_rebuilt.admin)
    assert cli.main([]) == cli.EXIT_ERROR
    assert cli.main(["--check"]) == cli.EXIT_ERROR
    assert "refused" in capsys.readouterr().err

    assert database_facts(pg_rebuilt.admin) == before


@pytest.mark.parametrize("damage", [stray_table, stray_function, missing_table, old_sweep_function])
def test_a_schema_that_is_not_what_the_ledger_says_is_refused_and_left_alone(  # U10
    pg_rebuilt: PgUrls, damage: Any
) -> None:
    fabricate_legacy(pg_rebuilt.admin)
    with psycopg.connect(pg_rebuilt.admin, autocommit=True) as conn:
        damage(conn)
    before = database_facts(pg_rebuilt.admin)

    with pytest.raises(MigrationError, match="refusing to adopt"):
        migrate(pg_rebuilt.admin)

    assert database_facts(pg_rebuilt.admin) == before


def test_a_version_row_that_disagrees_with_the_ledger_is_refused(pg_rebuilt: PgUrls) -> None:
    fabricate_legacy(pg_rebuilt.admin, keep_version_table=True)
    with psycopg.connect(pg_rebuilt.admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.alembic_version SET version_num = '0001'")
    before = database_facts(pg_rebuilt.admin)

    with pytest.raises(MigrationError, match="refusing to guess"):
        migrate(pg_rebuilt.admin)

    assert database_facts(pg_rebuilt.admin) == before


def test_a_ledger_with_foreign_columns_is_refused(pg_rebuilt: PgUrls) -> None:
    fabricate_legacy(pg_rebuilt.admin)
    with psycopg.connect(pg_rebuilt.admin, autocommit=True) as conn:
        conn.execute("ALTER TABLE rag.schema_migrations ADD COLUMN note text")
    before = database_facts(pg_rebuilt.admin)

    with pytest.raises(MigrationError, match="columns"):
        migrate(pg_rebuilt.admin)

    assert database_facts(pg_rebuilt.admin) == before


# --- crash safety ---


def test_a_crash_between_the_stamp_and_the_drop_heals_on_the_next_run(
    pg_rebuilt: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    fabricate_legacy(pg_rebuilt.admin)

    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated crash after the stamp")

    with monkeypatch.context() as patched:
        patched.setattr(adoption, "drop_legacy_ledger", crash)
        with pytest.raises(RuntimeError, match="simulated crash"):
            migrate(pg_rebuilt.admin)

    crashed = database_facts(pg_rebuilt.admin)
    assert crashed["revisions"] == [("0002",)]  # stamped (committed) ...
    assert crashed["ledger_rows"] == [ROW_1, ROW_2]  # ... not dropped
    assert crashed["flags"] == [("adopt-probe", True)]

    healed = migrate(pg_rebuilt.admin)

    assert healed.legacy_adopted and healed.applied == (3, 4, 5, 6)
    assert_adopted(pg_rebuilt.admin)
    assert_golden(pg_rebuilt.admin)


def test_a_database_with_both_records_at_the_same_revision_is_healed(pg_rebuilt: PgUrls) -> None:
    fabricate_legacy(pg_rebuilt.admin, keep_version_table=True)

    report = migrate(pg_rebuilt.admin)

    assert report.legacy_adopted and report.applied == (3, 4, 5, 6)
    assert_adopted(pg_rebuilt.admin)
    assert_golden(pg_rebuilt.admin)


def test_a_stamped_database_whose_ledger_no_longer_verifies_is_refused(
    pg_rebuilt: PgUrls,
) -> None:
    """Heal is not a back door: the leftover ledger must verify too."""
    fabricate_legacy(pg_rebuilt.admin, ((1, "init", "0" * 64), ROW_2), keep_version_table=True)
    before = database_facts(pg_rebuilt.admin)

    with pytest.raises(MigrationError, match="refus"):
        migrate(pg_rebuilt.admin)

    assert database_facts(pg_rebuilt.admin) == before


def test_the_drop_refuses_to_run_before_the_stamp_is_visible(pg_rebuilt: PgUrls) -> None:
    from rag_harness_service.migrations.connection import locked_connection

    fabricate_legacy(pg_rebuilt.admin)
    before = database_facts(pg_rebuilt.admin)

    with locked_connection(pg_rebuilt.admin) as connection:
        with pytest.raises(MigrationError, match="before the revision is stamped"):
            adoption.drop_legacy_ledger(connection, 2)

    assert database_facts(pg_rebuilt.admin) == before


# --- concurrency and the lock ---


def test_two_migrators_adopting_at_once_adopt_exactly_once(pg_rebuilt: PgUrls) -> None:
    fabricate_legacy(pg_rebuilt.admin)
    barrier = threading.Barrier(2)

    def run() -> MigrationReport:
        barrier.wait(timeout=30)
        return migrate(pg_rebuilt.admin)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run), pool.submit(run)]
        reports = [future.result(timeout=120) for future in futures]

    assert sorted(report.legacy_adopted for report in reports) == [False, True]
    assert sorted(report.applied for report in reports) == [(), (3, 4, 5, 6)]
    assert_adopted(pg_rebuilt.admin)
    assert_golden(pg_rebuilt.admin)


def test_adoption_waits_for_the_migration_lock_and_changes_nothing_meanwhile(
    pg_rebuilt: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    fabricate_legacy(pg_rebuilt.admin)
    before = database_facts(pg_rebuilt.admin)
    refused_once = threading.Event()

    def signal_then_sleep(seconds: float) -> None:
        refused_once.set()
        time.sleep(seconds)

    monkeypatch.setattr(connection_module, "time", SimpleNamespace(sleep=signal_then_sleep))
    results: list[MigrationReport] = []
    with psycopg.connect(pg_rebuilt.admin, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_ID,))
        worker = threading.Thread(target=lambda: results.append(migrate(pg_rebuilt.admin)))
        worker.start()
        try:
            assert refused_once.wait(timeout=30), "the migrator never tried for the lock"
            assert results == []
            assert database_facts(pg_rebuilt.admin) == before  # nothing adopted while locked out
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_ID,))
    worker.join(timeout=60)

    assert [report.legacy_adopted for report in results] == [True]
    assert_adopted(pg_rebuilt.admin)


# --- --check is read-only ---


def test_check_reports_a_legacy_database_as_pending_and_changes_nothing(
    pg_rebuilt: PgUrls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fabricate_legacy(pg_rebuilt.admin)
    before = database_facts(pg_rebuilt.admin)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_rebuilt.admin)

    report = migrate(pg_rebuilt.admin, dry_run=True)
    assert report.legacy_adoption_pending and not report.legacy_adopted and report.has_pending
    assert (report.current_version, report.pending) == (2, (3, 4, 5, 6))
    assert cli.main(["--check"]) == cli.EXIT_PENDING
    out = capsys.readouterr().out

    assert "would adopt a database migrated by the former runner" in out
    assert ADOPTED_FACT not in out
    assert database_facts(pg_rebuilt.admin) == before


def test_the_cli_report_line_says_it_adopted_and_a_second_check_is_clean(
    pg_rebuilt: PgUrls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fabricate_legacy(pg_rebuilt.admin)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_rebuilt.admin)

    assert cli.main([]) == cli.EXIT_OK
    first = capsys.readouterr().out
    assert first.count("\n") == 1 and first.strip().endswith(ADOPTED_FACT)
    assert "schema version 6" in first and "applied [3, 4, 5, 6]" in first

    assert cli.main(["--check"]) == cli.EXIT_OK
    second = capsys.readouterr().out
    assert "adopt" not in second and "pending []" in second
