"""Migration runner against the test database (needs Docker: -m postgres)."""

import psycopg
import pytest
from langgraph.checkpoint.postgres import PostgresSaver

from rag_harness_service.migrations import cli
from rag_harness_service.migrations import runner as runner_module
from rag_harness_service.migrations.runner import (
    MigrationError,
    checkpointer_target_version,
    latest_version,
    migrate,
)
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres


def test_second_migrate_applies_nothing(pg_migrated: PgUrls) -> None:
    report = migrate(pg_migrated.admin)
    assert report.applied == ()
    assert report.current_version == latest_version()
    assert not report.has_pending


def test_check_exits_zero_when_nothing_is_pending(
    pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_migrated.admin)
    assert cli.main(["--check"]) == 0
    out = capsys.readouterr()
    assert "pending []" in out.out
    assert pg_migrated.admin not in out.out + out.err  # the conninfo is never printed


def test_check_exits_one_and_changes_nothing_when_a_migration_is_pending(
    pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = runner_module.load_migrations()
    extra = runner_module.parse_migrations(
        {f"{m.version:04d}_{m.name}.sql": m.sql for m in real}
        | {f"{len(real) + 1:04d}_probe.sql": "SELECT 1"}
    )
    monkeypatch.setattr(runner_module, "load_migrations", lambda: extra)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", pg_migrated.admin)
    assert cli.main(["--check"]) == 1
    with psycopg.connect(pg_migrated.admin) as conn:
        (count,) = conn.execute("SELECT count(*) FROM rag.schema_migrations").fetchone()
    assert count == len(real)


def test_changed_checksum_is_refused(pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch) -> None:
    real = runner_module.load_migrations()
    edited = [real[0].__class__(real[0].version, real[0].name, "0" * 64, real[0].sql), *real[1:]]
    monkeypatch.setattr(runner_module, "load_migrations", lambda: edited)
    with pytest.raises(MigrationError, match="edited after it was applied"):
        migrate(pg_migrated.admin)


def test_every_known_migration_is_in_the_ledger_with_its_checksum(pg_migrated: PgUrls) -> None:
    known = runner_module.load_migrations()
    assert len(known) >= 2  # 0001_init and 0002_harden_stale_sweep
    with psycopg.connect(pg_migrated.admin) as conn:
        ledger = conn.execute(
            "SELECT version, name, sha256 FROM rag.schema_migrations ORDER BY version"
        ).fetchall()
    assert ledger == [(m.version, m.name, m.sha256) for m in known]


def test_changed_checksum_of_the_newest_migration_is_refused(
    pg_migrated: PgUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = runner_module.load_migrations()
    last = real[-1]
    edited = [*real[:-1], last.__class__(last.version, last.name, "0" * 64, last.sql)]
    monkeypatch.setattr(runner_module, "load_migrations", lambda: edited)
    with pytest.raises(MigrationError, match="edited after it was applied"):
        migrate(pg_migrated.admin)


def test_unknown_applied_version_is_refused(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.admin, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO rag.schema_migrations (version, name, sha256) VALUES (999, 'future', 'x')"
        )
        try:
            with pytest.raises(MigrationError, match="does not know"):
                migrate(pg_migrated.admin)
        finally:
            conn.execute("DELETE FROM rag.schema_migrations WHERE version = 999")


def test_checkpointer_version_matches_the_installed_saver(pg_migrated: PgUrls) -> None:
    report = migrate(pg_migrated.admin)
    assert report.checkpointer_version == len(PostgresSaver.MIGRATIONS) - 1
    assert report.checkpointer_version == checkpointer_target_version()


def test_runtime_role_can_use_checkpointer_tables(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.app, autocommit=True) as conn:
        conn.execute("SET search_path = langgraph")
        conn.execute("SELECT count(*) FROM checkpoints")
        conn.execute("SELECT count(*) FROM checkpoint_blobs")


def test_concurrent_runners_serialize_on_the_advisory_lock(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.admin, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", (runner_module.MIGRATION_LOCK_ID,))
        try:
            with psycopg.connect(pg_migrated.admin, autocommit=True) as probe:
                (got,) = probe.execute(
                    "SELECT pg_try_advisory_lock(%s)", (runner_module.MIGRATION_LOCK_ID,)
                ).fetchone()
            assert got is False, "a second session obtained the migration lock"
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (runner_module.MIGRATION_LOCK_ID,))
    # the lock is released again, so a normal run proceeds
    assert not migrate(pg_migrated.admin).has_pending
