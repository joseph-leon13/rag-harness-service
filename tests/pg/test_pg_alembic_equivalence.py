"""E2: a fresh database built through the migrator equals the committed golden in full.

The golden (tests/fixtures/schema/schema_0006.json) was first proven equal to what the former
numbered-SQL runner produced, then extended for each later revision. It is the permanent pin on
who may do what (RLS, policies, grants, the SECURITY DEFINER functions): editing any revision
changes a name, a default, a policy or a stored function body and fails here. It includes schema
`langgraph` (the checkpointer's tables
and the migrator's grants on them). Ledger relations are excluded from the snapshot by name; the
grant on rag.alembic_version is asserted in test_pg_migrations.py.
Destructive: each test drops schemas rag and langgraph (pg_rebuilt restores them afterwards).
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.runtime.environment import EnvironmentContext
from alembic.script import ScriptDirectory

from rag_harness_service import migrations
from rag_harness_service.migrations.connection import make_engine
from rag_harness_service.migrations.runner import MigrationReport, alembic_config, migrate
from tests.pgcatalog import diff_snapshots, snapshot
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "schema" / "schema_0006.json"
FUNCTION = "fail_stale_ingest_jobs"


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def take_snapshot(admin_url: str) -> dict[str, Any]:
    with psycopg.connect(admin_url) as conn:
        return snapshot(conn)


def assert_equal(label: str, expected: Any, actual: Any) -> None:
    lines = diff_snapshots(expected, actual)
    assert not lines, f"{label} differs:\n" + "\n".join(lines[:20])


def test_golden_was_taken_on_this_server_major(pg_migrated: PgUrls) -> None:
    major = take_snapshot(pg_migrated.admin)["server_major"]
    assert major == load_golden()["server_major"], (
        "the golden was taken on another PostgreSQL major: regenerate it from an Alembic build "
        "at 0006 and review the diff by hand"
    )


def test_a_fresh_database_built_by_the_migrator_equals_the_golden_in_full(  # E2
    pg_rebuilt: PgUrls,
) -> None:
    migrate(pg_rebuilt.admin, target="0006")

    assert_equal("fresh build vs golden", load_golden(), take_snapshot(pg_rebuilt.admin))


def test_the_golden_includes_the_checkpointer_tables_and_their_grants() -> None:
    golden = load_golden()["langgraph"]
    assert {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"} <= set(
        golden["relations"]
    )
    for name, relation in golden["relations"].items():
        runtime = {acl for acl in relation["acl"] if acl.startswith("rag_runtime:")}
        if name == "checkpoint_migrations":  # a version ledger: the runtime role only reads it
            assert runtime == {"rag_runtime:SELECT"}
        else:
            assert {"rag_runtime:SELECT", "rag_runtime:INSERT", "rag_runtime:UPDATE"} <= runtime


def test_diff_catches_a_runtime_write_grant_on_the_checkpointer_version_ledger() -> None:
    golden = load_golden()
    mutated = json.loads(json.dumps(golden))
    ledger = mutated["langgraph"]["relations"]["checkpoint_migrations"]
    ledger["acl"] = sorted([*ledger["acl"], "rag_runtime:INSERT"])

    lines = diff_snapshots(golden, mutated)

    assert lines
    assert all(line.startswith("langgraph.relations.checkpoint_migrations.acl") for line in lines)


def test_concurrent_first_runs_apply_each_revision_once_and_end_at_the_golden(  # U4
    pg_rebuilt: PgUrls,
) -> None:
    barrier = threading.Barrier(2)

    def run() -> MigrationReport:
        barrier.wait(timeout=30)
        return migrate(pg_rebuilt.admin, target="0006")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run), pool.submit(run)]
        reports = [future.result(timeout=120) for future in futures]

    assert sorted(report.applied for report in reports) == [(), (1, 2, 3, 4, 5, 6)]
    assert_equal("after two concurrent runs", load_golden(), take_snapshot(pg_rebuilt.admin))


def test_alembic_records_the_head_revision_in_the_rag_schema(pg_rebuilt: PgUrls) -> None:
    migrate(pg_rebuilt.admin, target="0006")
    with psycopg.connect(pg_rebuilt.admin) as conn:
        rows = conn.execute("SELECT version_num FROM rag.alembic_version").fetchall()
    assert rows == [("0006",)]


def test_stopping_at_0001_is_detected_as_different_from_the_golden(pg_rebuilt: PgUrls) -> None:
    """The comparison can fail: 0001 alone still has the old two-argument sweep function and none
    of the durable-upload table, the claim function or the lexical tables."""
    migrate(pg_rebuilt.admin, target="0001")
    lines = diff_snapshots(load_golden()["rag"], take_snapshot(pg_rebuilt.admin)["rag"])
    assert lines, "0001 and 0006 produced the same schema: the golden cannot see the hardening"
    # Only what 0002-0006 added or changed may differ: anything else means 0001 changed.
    allowed = (
        "functions.",
        "relations.ingest_jobs",
        "relations.ingest_uploads",
        "relations.chunk_",
        "relations.documents",
        "relations.chunks",
        "relations.traces",
    )
    assert all(line.startswith(allowed) for line in lines), lines
    assert any(FUNCTION in line for line in lines)
    assert any("claim_stale_ingest_jobs" in line for line in lines)


def test_stopping_at_0003_differs_from_the_golden_only_in_the_lexical_and_attribute_schema(
    pg_rebuilt: PgUrls,
) -> None:
    migrate(pg_rebuilt.admin, target="0003")
    lines = diff_snapshots(load_golden()["rag"], take_snapshot(pg_rebuilt.admin)["rag"])
    assert lines, "0003 and 0006 produced the same schema: the golden cannot see the lexical index"
    allowed = (
        "relations.chunk_",
        "relations.documents",
        "relations.chunks",
        "relations.ingest_jobs",
        "relations.ingest_uploads",
        "relations.traces",
    )
    assert all(line.startswith(allowed) for line in lines), lines
    assert any(line.startswith("relations.chunk_terms") for line in lines)


def test_downgrade_is_refused_and_leaves_the_database_untouched(pg_rebuilt: PgUrls) -> None:
    migrate(pg_rebuilt.admin, target="0002")
    engine = make_engine(pg_rebuilt.admin)
    with engine.connect() as connection:
        with pytest.raises(NotImplementedError, match="forward-only"):
            command.downgrade(alembic_config(connection), "0001")
    engine.dispose()
    with psycopg.connect(pg_rebuilt.admin) as conn:
        version = conn.execute("SELECT version_num FROM rag.alembic_version").fetchall()
        (overloads,) = conn.execute(
            "SELECT count(*) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'rag' AND p.proname = %s",
            (FUNCTION,),
        ).fetchone()
    assert version == [("0002",)]
    assert overloads == 1


# --- the comparison instrument itself (no database) ---


def test_diff_names_the_path_of_a_changed_leaf() -> None:
    golden = load_golden()["rag"]
    mutated = json.loads(json.dumps(golden))
    mutated["relations"]["chunks"]["constraints"]["chunks_check"]["definition"] = "CHECK (true)"
    lines = diff_snapshots(golden, mutated)
    assert len(lines) == 1
    assert lines[0].startswith("relations.chunks.constraints.chunks_check.definition: expected")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("relations", "documents", "force_rls"), True),  # FORCE instead of ENABLE
        (("relations", "documents", "policies", "tenant_isolation", "roles"), ["rag_app"]),
        (("relations", "traces", "acl"), ["rag_runtime:DELETE"]),
        (("relations", "traces", "column_acl"), {"answer": ["rag_runtime:UPDATE"]}),
        (("functions",), {}),  # the SECURITY DEFINER function missing
    ],
)
def test_diff_catches_security_shaped_perturbations(path: tuple[str, ...], value: Any) -> None:
    golden = load_golden()["rag"]
    mutated = json.loads(json.dumps(golden))
    node = mutated
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    assert diff_snapshots(golden, mutated)


def test_golden_pins_the_security_decisions() -> None:
    rag = load_golden()["rag"]
    tenant_tables = {
        "documents",
        "chunks",
        "ingest_jobs",
        "ingest_uploads",
        "chunk_parents",
        "chunk_terms",
        "chunk_identifiers",
        "traces",
        "feedback",
        "eval_examples",
        "episodes",
    }
    for name, relation in rag["relations"].items():
        if relation["kind"] != "r":
            continue
        assert relation["force_rls"] is False  # ENABLE only: the definer functions depend on it
        assert relation["rls"] is (name in tenant_tables)
    # Exactly two SECURITY DEFINER functions (the sweep and the claim), each with the same shape.
    names = sorted(key.split("(")[0] for key in rag["functions"])
    assert names == ["claim_stale_ingest_jobs", "fail_stale_ingest_jobs"], names
    for function in rag["functions"].values():
        assert function["security_definer"] is True
        assert function["config"] == ["search_path=pg_catalog, pg_temp"]
        assert function["acl"] == ["rag_owner:EXECUTE", "rag_runtime:EXECUTE"]  # PUBLIC revoked


# --- env.py error branches (no database) ---


def _run_env(config: Config) -> None:
    script = ScriptDirectory.from_config(config)
    with EnvironmentContext(config, script, fn=lambda rev, context: []):
        script.run_env()


def test_env_refuses_when_no_connection_is_supplied_and_no_settings_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The raw alembic command line supplies no connection; without MIGRATION_* settings it must
    refuse rather than guess a database (the authoring fallback is in test_pg_schema_drift.py)."""
    monkeypatch.delenv("MIGRATION_DATABASE_URL", raising=False)
    monkeypatch.delenv("RAG_SECRETS_DIR", raising=False)
    config = Config()
    config.set_main_option("script_location", str(Path(migrations.__file__).parent))
    with pytest.raises(RuntimeError, match="no connection supplied.*MIGRATION_DATABASE_URL"):
        _run_env(config)


def test_env_refuses_offline_mode() -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(migrations.__file__).parent))
    script = ScriptDirectory.from_config(config)
    with pytest.raises(RuntimeError, match="offline"):
        with EnvironmentContext(config, script, fn=lambda rev, context: [], as_sql=True):
            script.run_env()
