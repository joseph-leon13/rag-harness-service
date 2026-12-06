"""The migrator against the test database (needs Docker: -m postgres).

Tests that change the schema or the version row use `pg_rebuilt` (an empty database that is
migrated again afterwards) or restore what they touched; the session lock keeps them alone.
"""

import logging
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import errors
from sqlalchemy.exc import SQLAlchemyError

from rag_harness_service import migrations
from rag_harness_service.migrations import cli
from rag_harness_service.migrations import connection as connection_module
from rag_harness_service.migrations import runner as runner_module
from rag_harness_service.migrations.connection import MIGRATION_LOCK_ID
from rag_harness_service.migrations.runner import (
    MigrationError,
    MigrationReport,
    checkpointer_target_version,
    latest_version,
    migrate,
)
from tests.pgtest import PgUrls, truncate_all

pytestmark = pytest.mark.postgres

VERSIONS_DIR = Path(migrations.__file__).parent / "versions"
HEAD = f"{latest_version():04d}"
SWEEP = "fail_stale_ingest_jobs"


def recorded_revisions(admin_url: str) -> list[str]:
    with psycopg.connect(admin_url) as conn:
        rows = conn.execute("SELECT version_num FROM rag.alembic_version ORDER BY 1").fetchall()
    return [row[0] for row in rows]


def sweep_signatures(admin_url: str) -> list[str]:
    with psycopg.connect(admin_url) as conn:
        rows = conn.execute(
            "SELECT pg_get_function_identity_arguments(p.oid) FROM pg_proc p "
            "JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'rag' AND p.proname = %s ORDER BY 1",
            (SWEEP,),
        ).fetchall()
    return [row[0] for row in rows]


def schema_rag_exists(admin_url: str) -> bool:
    with psycopg.connect(admin_url) as conn:
        row = conn.execute("SELECT to_regnamespace('rag') IS NOT NULL").fetchone()
    return bool(row and row[0])


def use_versions_dir(monkeypatch: pytest.MonkeyPatch, directory: Path) -> None:
    """Make the migrator read its revisions from `directory` instead of the packaged ones."""
    real = runner_module.alembic_config

    def patched(connection):  # type: ignore[no-untyped-def]
        config = real(connection)
        config.set_main_option("version_locations", str(directory))
        return config

    monkeypatch.setattr(runner_module, "alembic_config", patched)


def copy_versions(destination: Path) -> Path:
    shutil.copytree(VERSIONS_DIR, destination, ignore=shutil.ignore_patterns("__pycache__"))
    return destination


PROBE_REVISION = '''"""0003_probe: a test-only pending revision."""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("SELECT 1")


def downgrade() -> None:
    raise NotImplementedError("forward-only")
'''


# --- the normal path ---


def test_second_migrate_applies_nothing(pg_migrated: PgUrls) -> None:
    report = migrate(pg_migrated.admin)
    assert report.applied == ()
    assert report.current_version == latest_version()
    assert not report.has_pending


def test_a_fresh_database_gets_schema_rag_created_by_the_migrator(pg_rebuilt: PgUrls) -> None:
    assert not schema_rag_exists(pg_rebuilt.admin)

    report = migrate(pg_rebuilt.admin)

    assert report.applied == tuple(range(1, latest_version() + 1))
    assert recorded_revisions(pg_rebuilt.admin) == [HEAD]


def test_target_stops_at_the_requested_revision_and_the_next_run_continues(
    pg_rebuilt: PgUrls,
) -> None:
    first = migrate(pg_rebuilt.admin, target="0001")
    assert (first.applied, first.current_version) == ((1,), 1)
    assert recorded_revisions(pg_rebuilt.admin) == ["0001"]
    assert migrate(pg_rebuilt.admin, dry_run=True, target="0002").pending == (2,)

    second = migrate(pg_rebuilt.admin)

    assert (second.applied, second.current_version) == ((2,), 2)


def test_an_unknown_target_is_refused_before_anything_is_created(pg_rebuilt: PgUrls) -> None:
    with pytest.raises(MigrationError, match="unknown target"):
        migrate(pg_rebuilt.admin, target="0999")
    assert not schema_rag_exists(pg_rebuilt.admin)


def test_a_dry_run_reports_everything_pending_and_creates_nothing(pg_rebuilt: PgUrls) -> None:
    report = migrate(pg_rebuilt.admin, dry_run=True)

    assert report.applied == () and report.pending == (1, 2) and report.current_version == 0
    assert report.checkpointer_version is None and report.checkpointer_pending
    assert not schema_rag_exists(pg_rebuilt.admin)


def test_checkpointer_version_matches_the_installed_saver(pg_migrated: PgUrls) -> None:
    report = migrate(pg_migrated.admin)
    assert report.checkpointer_version == len(PostgresSaver.MIGRATIONS) - 1
    assert report.checkpointer_version == checkpointer_target_version()


def test_runtime_role_can_use_checkpointer_tables(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.app, autocommit=True) as conn:
        conn.execute("SET search_path = langgraph")
        conn.execute("SELECT count(*) FROM checkpoints")
        conn.execute("SELECT count(*) FROM checkpoint_blobs")


# --- the version table: who may read it (the golden excludes ledger relations by name) ---


LEDGERS = {"rag.alembic_version": "version_num", "langgraph.checkpoint_migrations": "v"}


def ledger_acl(admin_url: str, table: str) -> tuple[list[tuple[str, str]], int]:
    """(table-level (grantee, privilege) rows, number of columns carrying a column ACL)."""
    with psycopg.connect(admin_url) as conn:
        acl = conn.execute(
            "SELECT a.grantee::regrole::text, a.privilege_type "
            "FROM pg_class c, aclexplode(coalesce(c.relacl, acldefault('r', c.relowner))) a "
            "WHERE c.oid = %s::regclass ORDER BY 1, 2",
            (table,),
        ).fetchall()
        (column_acls,) = conn.execute(
            "SELECT count(*) FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND attacl IS NOT NULL",
            (table,),
        ).fetchone()
    return acl, column_acls


@pytest.mark.parametrize("table", LEDGERS)
def test_ledger_grants_are_exactly_owner_all_and_runtime_select(
    pg_migrated: PgUrls, table: str
) -> None:
    acl, column_acls = ledger_acl(pg_migrated.admin, table)

    assert {grantee for grantee, _ in acl} == {"rag_owner", "rag_runtime"}  # no PUBLIC, no rag_app
    assert [privilege for grantee, privilege in acl if grantee == "rag_runtime"] == ["SELECT"]
    assert column_acls == 0


@pytest.mark.parametrize("table", LEDGERS)
def test_a_stray_privilege_on_a_ledger_is_removed_by_the_next_run(
    pg_migrated: PgUrls, table: str
) -> None:
    try:
        with psycopg.connect(pg_migrated.admin, autocommit=True) as conn:
            conn.execute(f"GRANT UPDATE, DELETE ON {table} TO rag_runtime")
            conn.execute(f"GRANT INSERT ON {table} TO rag_app")
            conn.execute(f"GRANT SELECT ON {table} TO PUBLIC")
            conn.execute(f"GRANT UPDATE ({LEDGERS[table]}) ON {table} TO rag_app")
    finally:
        migrate(pg_migrated.admin)  # at head already: only the post-steps run
    acl, column_acls = ledger_acl(pg_migrated.admin, table)

    assert {grantee for grantee, _ in acl} == {"rag_owner", "rag_runtime"}
    assert [privilege for grantee, privilege in acl if grantee == "rag_runtime"] == ["SELECT"]
    assert column_acls == 0


def test_the_runtime_role_cannot_write_the_checkpointer_version_ledger(
    pg_migrated: PgUrls,
) -> None:
    """A runtime-side write could fake the checkpointer version and make setup() skip steps."""
    with psycopg.connect(pg_migrated.app, autocommit=True) as app:
        assert app.execute("SELECT max(v) FROM langgraph.checkpoint_migrations").fetchone()
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute("INSERT INTO langgraph.checkpoint_migrations (v) VALUES (999)")
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute("UPDATE langgraph.checkpoint_migrations SET v = 999")
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute("DELETE FROM langgraph.checkpoint_migrations")


def test_runtime_role_may_only_read_the_version_table(pg_migrated: PgUrls) -> None:

    with psycopg.connect(pg_migrated.app, autocommit=True) as app:
        assert app.execute("SELECT version_num FROM rag.alembic_version").fetchall() == [(HEAD,)]
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute("DELETE FROM rag.alembic_version")
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute("INSERT INTO rag.alembic_version (version_num) VALUES ('0999')")


def test_the_grant_is_restored_by_the_next_run(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.admin, autocommit=True) as conn:
        conn.execute("REVOKE SELECT ON rag.alembic_version FROM rag_runtime")
    try:
        with psycopg.connect(pg_migrated.app, autocommit=True) as app:
            with pytest.raises(errors.InsufficientPrivilege):
                app.execute("SELECT version_num FROM rag.alembic_version")
    finally:
        migrate(pg_migrated.admin)  # at head already: only the post-steps run
    with psycopg.connect(pg_migrated.app, autocommit=True) as app:
        assert app.execute("SELECT count(*) FROM rag.alembic_version").fetchone() == (1,)


def test_truncate_all_keeps_the_version_row_and_the_checkpointer_ledger(  # U13
    pg_migrated: PgUrls,
) -> None:
    truncate_all(pg_migrated.admin)

    assert recorded_revisions(pg_migrated.admin) == [HEAD]
    with psycopg.connect(pg_migrated.admin) as conn:
        (count,) = conn.execute("SELECT count(*) FROM langgraph.checkpoint_migrations").fetchone()
    assert count > 0
    assert migrate(pg_migrated.admin).applied == ()  # and the migrator still accepts the database


# --- --check (U12) ---


def test_check_exits_zero_when_nothing_is_pending(
    pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_migrated.admin)
    assert cli.main(["--check"]) == 0
    out = capsys.readouterr()
    assert "pending []" in out.out
    assert pg_migrated.admin not in out.out + out.err  # the conninfo is never printed


def test_check_exits_one_and_changes_nothing_when_a_revision_is_pending(
    pg_migrated: PgUrls,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    versions = copy_versions(tmp_path / "versions")
    (versions / "0003_probe.py").write_text(PROBE_REVISION, encoding="utf-8")
    use_versions_dir(monkeypatch, versions)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_migrated.admin)

    assert cli.main(["--check"]) == 1

    assert "pending [3]" in capsys.readouterr().out
    assert recorded_revisions(pg_migrated.admin) == [HEAD]


# --- unhappy paths ---


def test_a_failing_revision_rolls_back_alone_and_the_next_run_heals(  # U1
    pg_rebuilt: PgUrls, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    versions = copy_versions(tmp_path / "versions")
    broken = versions / "0002_harden_stale_sweep.py"
    text = broken.read_text(encoding="utf-8")
    assert "\n\n\ndef downgrade" in text
    broken.write_text(
        text.replace("\n\n\ndef downgrade", '\n    op.execute("SELECT 1 / 0")\n\n\ndef downgrade'),
        encoding="utf-8",
    )
    with monkeypatch.context() as patched:
        use_versions_dir(patched, versions)
        with pytest.raises(SQLAlchemyError):
            migrate(pg_rebuilt.admin)

    assert recorded_revisions(pg_rebuilt.admin) == ["0001"]
    assert sweep_signatures(pg_rebuilt.admin) == ["p_lease_seconds double precision, p_error text"]
    healed = migrate(pg_rebuilt.admin)
    assert healed.applied == (2,)
    assert sweep_signatures(pg_rebuilt.admin) == ["p_lease_seconds double precision"]


def test_a_second_migrator_waits_for_the_lock_then_finds_nothing_to_do(  # U3
    pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused_once = threading.Event()  # set when the migrator's first lock attempt has failed

    def signal_then_sleep(seconds: float) -> None:
        refused_once.set()
        time.sleep(seconds)

    monkeypatch.setattr(connection_module, "time", SimpleNamespace(sleep=signal_then_sleep))
    results: list[MigrationReport] = []
    with psycopg.connect(pg_migrated.admin, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_ID,))
        worker = threading.Thread(target=lambda: results.append(migrate(pg_migrated.admin)))
        worker.start()
        try:
            assert refused_once.wait(timeout=30), "the migrator never tried for the lock"
            assert results == []  # still waiting while the lock is held
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_ID,))
    worker.join(timeout=60)

    assert not worker.is_alive()
    assert [report.applied for report in results] == [()]


def test_a_waiting_migrator_holds_no_snapshot_that_could_stall_concurrent_index_builds(
    pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a BLOCKED pg_advisory_lock kept a snapshot, and the checkpointer's
    CREATE INDEX CONCURRENTLY waited for it while the waiter waited for the holder (a deadlock
    PostgreSQL cannot see). While waiting, the migrator's session must not be inside a
    transaction."""
    sampled: list[tuple[str | None, str]] = []

    def sample_then_sleep(seconds: float) -> None:
        with psycopg.connect(pg_migrated.admin, autocommit=True) as probe:
            sampled.extend(
                probe.execute(
                    "SELECT xact_start::text, state FROM pg_stat_activity "
                    "WHERE datname = current_database() AND pid <> pg_backend_pid() "
                    "AND state <> 'active'"
                ).fetchall()
            )
        sample_event.set()
        time.sleep(seconds)

    sample_event = threading.Event()
    monkeypatch.setattr(connection_module, "time", SimpleNamespace(sleep=sample_then_sleep))
    with psycopg.connect(pg_migrated.admin, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_ID,))
        worker = threading.Thread(target=lambda: migrate(pg_migrated.admin))
        worker.start()
        try:
            assert sample_event.wait(timeout=30)
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_ID,))
    worker.join(timeout=60)

    # the migrator slept between polls: every idle session in the database (the pytest session's
    # own lock holder included) was outside a transaction
    assert sampled and all(xact_start is None for xact_start, _ in sampled), sampled


@pytest.mark.parametrize("via", ["migrate", "cli"])
def test_the_app_role_is_refused_before_anything_changes(  # U5
    pg_migrated: PgUrls,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    via: str,
) -> None:
    password = psycopg.conninfo.conninfo_to_dict(pg_migrated.app)["password"]
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_migrated.app)

    if via == "migrate":
        with pytest.raises(MigrationError, match="app role") as refused:
            migrate(pg_migrated.app)
        assert password not in str(refused.value)
    else:
        assert cli.main([]) == cli.EXIT_ERROR
        output = capsys.readouterr()
        assert "refused" in output.err
        assert password not in output.out + output.err
    assert recorded_revisions(pg_migrated.admin) == [HEAD]


def test_tables_without_a_revision_record_are_refused_and_left_alone(  # U6
    pg_rebuilt: PgUrls,
) -> None:
    with psycopg.connect(pg_rebuilt.admin, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA rag")
        conn.execute("CREATE TABLE rag.documents (tenant_id text)")

    with pytest.raises(MigrationError, match="tables without a revision record"):
        migrate(pg_rebuilt.admin)

    with psycopg.connect(pg_rebuilt.admin) as conn:
        (version_table,) = conn.execute("SELECT to_regclass('rag.alembic_version')").fetchone()
        (columns,) = conn.execute(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_schema = 'rag' AND table_name = 'documents'"
        ).fetchone()
    assert version_table is None and columns == 1


@pytest.mark.parametrize("recorded", ["0999", "abc123"])
def test_a_revision_this_build_does_not_know_is_refused(  # U7
    pg_migrated: PgUrls,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    recorded: str,
) -> None:
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_migrated.admin)
    with psycopg.connect(pg_migrated.admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.alembic_version SET version_num = %s", (recorded,))
        try:
            with pytest.raises(MigrationError, match="does not know"):
                migrate(pg_migrated.admin)
            assert cli.main(["--check"]) == cli.EXIT_ERROR
            assert "does not know" in capsys.readouterr().err
        finally:
            conn.execute("UPDATE rag.alembic_version SET version_num = %s", (HEAD,))


def test_two_version_rows_are_refused(pg_migrated: PgUrls) -> None:  # U8
    with psycopg.connect(pg_migrated.admin, autocommit=True) as conn:
        conn.execute("INSERT INTO rag.alembic_version (version_num) VALUES ('0001')")
        try:
            with pytest.raises(MigrationError, match="branched"):
                migrate(pg_migrated.admin)
        finally:
            conn.execute("DELETE FROM rag.alembic_version WHERE version_num = '0001'")
    assert recorded_revisions(pg_migrated.admin) == [HEAD]


def make_legacy_ledger(admin_url: str) -> None:
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(
            "CREATE TABLE rag.schema_migrations (version integer PRIMARY KEY, name text NOT NULL, "
            "sha256 text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())"
        )


@pytest.mark.parametrize("keep_version_table", [False, True])
def test_a_database_with_the_former_runners_ledger_is_refused_and_left_alone(
    pg_rebuilt: PgUrls,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    keep_version_table: bool,
) -> None:
    migrate(pg_rebuilt.admin)
    make_legacy_ledger(pg_rebuilt.admin)
    if not keep_version_table:
        with psycopg.connect(pg_rebuilt.admin, autocommit=True) as conn:
            conn.execute("DROP TABLE rag.alembic_version")
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_rebuilt.admin)

    with pytest.raises(MigrationError, match="schema_migrations exists"):
        migrate(pg_rebuilt.admin)
    assert cli.main(["--check"]) == cli.EXIT_ERROR
    assert "schema_migrations exists" in capsys.readouterr().err

    with psycopg.connect(pg_rebuilt.admin) as conn:
        (documents,) = conn.execute("SELECT to_regclass('rag.documents')").fetchone()
        (version_table,) = conn.execute("SELECT to_regclass('rag.alembic_version')").fetchone()
    assert documents is not None
    assert (version_table is not None) is keep_version_table


def test_an_unexpected_error_exits_with_the_error_code_not_the_pending_code(
    pg_migrated: PgUrls,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A revision whose down_revision names nothing raises KeyError inside Alembic. Python's
    traceback exit code is 1, which --check reads as 'a migration is pending'."""
    versions = copy_versions(tmp_path / "versions")
    orphan = PROBE_REVISION.replace('down_revision = "0002"', 'down_revision = "0099"')
    (versions / "0003_orphan.py").write_text(orphan, encoding="utf-8")
    use_versions_dir(monkeypatch, versions)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_migrated.admin)

    assert cli.main(["--check"]) == cli.EXIT_ERROR != cli.EXIT_PENDING

    err = capsys.readouterr().err
    assert "unexpected error: KeyError" in err
    assert pg_migrated.admin not in err
    assert recorded_revisions(pg_migrated.admin) == [HEAD]


def test_a_migrator_stuck_behind_the_lock_logs_a_warning_naming_only_the_lock_id(
    pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(connection_module, "LOCK_POLL_SECONDS", 0.01)
    monkeypatch.setattr(connection_module, "LOCK_WARN_SECONDS", 0.05)
    with psycopg.connect(pg_migrated.admin, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_ID,))
        worker = threading.Thread(target=lambda: migrate(pg_migrated.admin))
        with caplog.at_level(logging.WARNING, logger=connection_module.logger.name):
            worker.start()
            deadline = time.monotonic() + 30
            while len(caplog.records) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
        holder.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_ID,))
    worker.join(timeout=60)

    warnings = [r.getMessage() for r in caplog.records if "migration lock" in r.getMessage()]
    assert len(warnings) >= 2  # repeated, once per interval
    assert all(str(MIGRATION_LOCK_ID) in message for message in warnings)
    assert pg_migrated.admin not in caplog.text
