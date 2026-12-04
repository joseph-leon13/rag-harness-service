"""Migration runner and CLI without a database."""

import hashlib

import pytest

from rag_harness_service.migrations import cli
from rag_harness_service.migrations.runner import (
    MigrationError,
    latest_version,
    load_migrations,
    parse_migrations,
)
from rag_harness_service.repositories.base import (
    INGEST_INTERRUPTED_ERROR,
    MIN_STALE_LEASE_SECONDS,
)


def test_packaged_migrations_load_in_order_and_hash_their_text() -> None:
    migrations = load_migrations()
    assert [m.version for m in migrations] == list(range(1, len(migrations) + 1))
    assert migrations[0].name == "init"
    assert migrations[0].sha256 == hashlib.sha256(migrations[0].sql.encode()).hexdigest()
    assert latest_version() == len(migrations)


def test_gap_in_versions_is_refused() -> None:
    with pytest.raises(MigrationError, match="exactly 1"):
        parse_migrations({"0001_a.sql": "x", "0003_c.sql": "x"})


def test_set_not_starting_at_one_is_refused() -> None:
    with pytest.raises(MigrationError, match="exactly 1"):
        parse_migrations({"0002_b.sql": "x"})


def test_malformed_file_names_are_refused() -> None:
    for bad in ("1_init.sql", "0001_Init.sql", "0001-init.sql", "0001_init.SQL", "init.sql"):
        with pytest.raises(MigrationError, match="bad migration file name"):
            parse_migrations({bad: "x"})


def test_changing_the_text_changes_the_checksum() -> None:
    first = parse_migrations({"0001_a.sql": "SELECT 1"})[0]
    second = parse_migrations({"0001_a.sql": "SELECT 2"})[0]
    assert first.sha256 != second.sha256


def test_init_migration_keeps_its_load_bearing_statements() -> None:
    sql = load_migrations()[0].sql
    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "FORCE ROW LEVEL SECURITY" not in sql  # the plan chooses ENABLE; see R3
    assert "SECURITY DEFINER" in sql and "SET search_path = pg_catalog, pg_temp" in sql
    assert 'COLLATE "C"' in sql
    lowered = sql.lower()
    assert "using hnsw" not in lowered and "using ivfflat" not in lowered
    assert "create extension" not in lowered.replace("a superuser must create extension", "")


INIT_SHA256 = "46081888ec876959982cc862e714d248f71e98c54c184159ee4b1e5ea06fd3ec"


def test_init_migration_is_frozen_and_the_sweep_hardening_is_a_new_migration() -> None:
    """Applied migrations are checksum-enforced: 0001 may never change; fixes go in 0002+."""
    migrations = load_migrations()
    assert migrations[0].sha256 == INIT_SHA256
    assert [(m.version, m.name) for m in migrations[:2]] == [
        (1, "init"),
        (2, "harden_stale_sweep"),
    ]


def test_sweep_migration_floors_the_lease_pins_the_error_and_keeps_the_grants() -> None:
    sql = load_migrations()[1].sql
    assert "DROP FUNCTION rag.fail_stale_ingest_jobs(double precision, text)" in sql
    assert "CREATE FUNCTION rag.fail_stale_ingest_jobs(p_lease_seconds double precision)" in sql
    assert "SECURITY DEFINER SET search_path = pg_catalog, pg_temp" in sql
    assert "greatest(coalesce(nullif(p_lease_seconds, 'NaN'::double precision), 30), 30)" in sql
    assert INGEST_INTERRUPTED_ERROR in sql and "p_error" not in sql.split("DROP FUNCTION")[1]
    assert "REVOKE ALL ON FUNCTION rag.fail_stale_ingest_jobs(double precision) FROM PUBLIC" in sql
    assert (
        "GRANT EXECUTE ON FUNCTION rag.fail_stale_ingest_jobs(double precision) TO rag_runtime"
        in sql
    )
    assert str(int(MIN_STALE_LEASE_SECONDS)) in sql


def test_cli_without_a_database_url_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("MIGRATION_DATABASE_URL", raising=False)
    monkeypatch.delenv("RAG_SECRETS_DIR", raising=False)
    assert cli.main([]) == cli.EXIT_ERROR
    assert "database_url" in capsys.readouterr().err


def test_cli_unreachable_database_reports_the_error_class_not_the_conninfo(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "hunter2-should-never-print"
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL", f"postgresql://u:{secret}@127.0.0.1:1/x?connect_timeout=1"
    )
    assert cli.main(["--check"]) == cli.EXIT_ERROR
    captured = capsys.readouterr()
    assert "OperationalError" in captured.err
    assert secret not in captured.out + captured.err
