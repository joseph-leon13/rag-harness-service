"""Migrator decisions and CLI without a database (the Postgres half is tests/pg/)."""

import ast
from pathlib import Path

import pytest
from alembic.script import ScriptDirectory

from rag_harness_service import migrations
from rag_harness_service.migrations import cli, connection
from rag_harness_service.migrations.runner import (
    DatabaseState,
    MigrationError,
    MigrationReport,
    alembic_config,
    check_state,
    latest_version,
)
from rag_harness_service.migrations.versioning import parse_revision_files
from rag_harness_service.repositories.base import (
    INGEST_INTERRUPTED_ERROR,
    MIN_STALE_LEASE_SECONDS,
)

VERSIONS_DIR = Path(migrations.__file__).parent / "versions"


def revision_files() -> list[str]:
    return sorted(path.name for path in VERSIONS_DIR.glob("*.py"))


def test_packaged_revisions_load_in_order_and_match_the_alembic_head() -> None:
    parsed = parse_revision_files(revision_files())
    assert [version for version, _ in parsed] == list(range(1, len(parsed) + 1))
    assert parsed[0] == (1, "init")
    assert latest_version() == len(parsed)


def test_alembic_head_equals_the_version_the_app_expects() -> None:
    config = alembic_config(None)  # type: ignore[arg-type]  # reading history needs no connection
    head = ScriptDirectory.from_config(config).get_current_head()
    assert head is not None and int(head) == latest_version()


def test_gap_in_revisions_is_refused() -> None:
    with pytest.raises(MigrationError, match="exactly 1"):
        parse_revision_files(["0001_a.py", "0003_c.py"])


def test_set_not_starting_at_one_is_refused() -> None:
    with pytest.raises(MigrationError, match="exactly 1"):
        parse_revision_files(["0002_b.py"])


def test_duplicate_revision_ids_are_refused() -> None:
    with pytest.raises(MigrationError, match="duplicate"):
        parse_revision_files(["0001_a.py", "0001_b.py"])


def test_malformed_file_names_are_refused() -> None:
    for bad in ("1_init.py", "0001_Init.py", "0001-init.py", "0001_init.PY", "init.py"):
        with pytest.raises(MigrationError, match="bad revision file name"):
            parse_revision_files([bad])


def test_sweep_revision_pins_the_constants_the_repository_shares() -> None:
    """The golden pins the stored function body; this ties it to the Python constants it mirrors."""
    source = (VERSIONS_DIR / "0002_harden_stale_sweep.py").read_text(encoding="utf-8")
    assert INGEST_INTERRUPTED_ERROR in source
    seconds = int(MIN_STALE_LEASE_SECONDS)
    floor = f"greatest(coalesce(nullif(p_lease_seconds, 'NaN'::double precision), {seconds})"
    assert floor in source


# --- check_state: the refusals, decided without a database (U6, U7, U8 and the legacy ledger) ---

KNOWN = {"0001", "0002"}


def state(
    revisions: tuple[str, ...] = (), *, legacy: bool = False, tables: bool = False
) -> DatabaseState:
    return DatabaseState(revisions, legacy, tables)


def test_an_empty_database_is_fresh_and_a_recorded_revision_is_the_starting_point() -> None:
    assert check_state(state(), KNOWN) is None
    assert check_state(state(("0001",), tables=True), KNOWN) == "0001"


def test_tables_without_a_revision_record_are_refused() -> None:
    with pytest.raises(MigrationError, match="tables without a revision record"):
        check_state(state(tables=True), KNOWN)


@pytest.mark.parametrize("revision", ["0999", "abc123", "0003"])
def test_a_revision_this_build_does_not_know_is_refused(revision: str) -> None:
    with pytest.raises(MigrationError, match="does not know"):
        check_state(state((revision,), tables=True), KNOWN)


def test_two_version_rows_are_a_branched_history_and_refused() -> None:
    with pytest.raises(MigrationError, match="branched"):
        check_state(state(("0001", "0002"), tables=True), KNOWN)


@pytest.mark.parametrize("revisions", [(), ("0002",)])
def test_the_former_runners_ledger_is_refused_with_or_without_a_revision(
    revisions: tuple[str, ...],
) -> None:
    with pytest.raises(MigrationError, match="schema_migrations exists"):
        check_state(state(revisions, legacy=True, tables=True), KNOWN)


def test_report_has_pending_covers_revisions_and_the_checkpointer() -> None:
    quiet = MigrationReport((), (), 2, 9, False)
    assert not quiet.has_pending
    assert MigrationReport((), (3,), 2, 9, False).has_pending
    assert MigrationReport((), (), 2, None, True).has_pending
    assert MigrationReport((), (), 2, 9, False, legacy_adoption_pending=True).has_pending
    assert not MigrationReport((), (), 2, 9, False, legacy_adopted=True).has_pending  # done


def test_the_cli_report_line_names_the_adoption(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MIGRATION_DATABASE_URL", "postgresql://u@h/d")
    for report, fact in (
        (MigrationReport((), (), 2, 9, False, legacy_adopted=True), "adopted a database"),
        (
            MigrationReport((), (), 2, 9, False, legacy_adoption_pending=True),
            "would adopt a database",
        ),
        (MigrationReport((), (), 2, 9, False), None),
    ):
        monkeypatch.setattr(cli, "migrate", lambda *args, _r=report, **kwargs: _r)
        cli.main([])
        line = capsys.readouterr().out
        assert line.count("\n") == 1
        assert (fact in line) if fact else ("adopt" not in line)


# --- the CLI ---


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


def test_the_lock_key_and_driver_are_pinned() -> None:
    assert connection.MIGRATION_LOCK_ID == 7216309115220419413  # the former runner's key
    engine = connection.make_engine("host=127.0.0.1 port=1")
    assert engine.dialect.driver == "psycopg"  # explicit driver, no default guessing
    engine.dispose()


# --- the revision files: name prefix, id inside the file, contiguity ---


def revision_ids_by_file(directory: Path) -> dict[str, str | None]:
    """{file name: the string assigned to `revision` at module level}, read without importing."""
    found: dict[str, str | None] = {}
    for path in sorted(directory.glob("*.py")):
        value = None
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and [
                t.id for t in node.targets if isinstance(t, ast.Name)
            ] == ["revision"]:
                value = ast.literal_eval(node.value)
        found[path.name] = value
    return found


def revision_id_problems(directory: Path) -> list[str]:
    ids = revision_ids_by_file(directory)
    problems = [
        f"{name}: file prefix {name[:4]} but revision id {revision!r}"
        for name, revision in ids.items()
        if revision != name[:4]
    ]
    prefixes = sorted(int(name[:4]) for name in ids)
    if prefixes != list(range(1, len(prefixes) + 1)):
        problems.append(f"ids are not contiguous from 0001: {prefixes}")
    return problems


def test_every_packaged_revision_id_matches_its_file_prefix_and_ids_are_contiguous() -> None:
    assert revision_id_problems(VERSIONS_DIR) == []


def test_the_revision_id_gate_catches_a_mismatch_and_a_gap(tmp_path: Path) -> None:
    (tmp_path / "0001_a.py").write_text('revision = "0001"\n', encoding="utf-8")
    (tmp_path / "0002_b.py").write_text('revision = "0003"\n', encoding="utf-8")
    (tmp_path / "0004_c.py").write_text('revision = "0004"\n', encoding="utf-8")
    (tmp_path / "0005_d.py").write_text("x = 1\n", encoding="utf-8")

    problems = revision_id_problems(tmp_path)

    assert any("0002_b.py" in p and "'0003'" in p for p in problems)
    assert any("0005_d.py" in p and "None" in p for p in problems)
    assert any("not contiguous" in p for p in problems)
