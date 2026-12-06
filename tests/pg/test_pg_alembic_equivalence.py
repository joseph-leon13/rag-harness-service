"""E1: the frozen Alembic revisions rebuild exactly the schema the old numbered-SQL runner made.

Three things must be equal for schema `rag` and for the `langgraph` schema object: the catalog
snapshot after the old runner, after Alembic revisions 0001 and 0002, and the committed golden
(tests/fixtures/schema/schema_0002.json). The golden stays after the old runner is gone: it is
the permanent pin on who may do what (RLS, policies, grants, the SECURITY DEFINER sweep).
Destructive: each test drops schemas rag and langgraph (pg_rebuilt restores them afterwards).
"""

import json
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.runtime.environment import EnvironmentContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from rag_harness_service import migrations
from rag_harness_service.migrations.runner import migrate
from tests.pgcatalog import diff_snapshots, drop_owned_schemas, snapshot
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "schema" / "schema_0002.json"
FUNCTION = "fail_stale_ingest_jobs"


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def alembic_config(connection: Any) -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(migrations.__file__).parent))
    config.attributes["connection"] = connection
    return config


def build_with_alembic(admin_url: str, target: str = "0002") -> None:
    """Upgrade an empty database with Alembic alone (the old runner is not involved)."""
    engine = create_engine(
        "postgresql+psycopg://", creator=lambda: psycopg.connect(admin_url), poolclass=NullPool
    )
    with engine.connect() as connection:
        connection.execute(text("CREATE SCHEMA IF NOT EXISTS rag"))
        connection.commit()  # hand Alembic an idle connection so it owns the transactions
        command.upgrade(alembic_config(connection), target)
    engine.dispose()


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
        "at 0002 and review the diff by hand"
    )


def test_old_runner_alembic_and_golden_agree(pg_rebuilt: PgUrls) -> None:
    golden = load_golden()

    migrate(pg_rebuilt.admin)  # the old numbered-SQL runner
    old = take_snapshot(pg_rebuilt.admin)
    drop_owned_schemas(pg_rebuilt.admin)
    build_with_alembic(pg_rebuilt.admin)
    new = take_snapshot(pg_rebuilt.admin)

    assert_equal("rag: old runner vs golden", golden["rag"], old["rag"])
    assert_equal("rag: alembic vs golden", golden["rag"], new["rag"])
    assert_equal("rag: alembic vs old runner", old["rag"], new["rag"])
    # Alembic does not run the checkpointer's own setup (that is the migrator's job), so only the
    # schema object itself is comparable here; the whole golden is compared once the migrator
    # drives Alembic.
    assert_equal(
        "langgraph schema: old runner", golden["langgraph"]["schema"], old["langgraph"]["schema"]
    )
    assert_equal(
        "langgraph schema: alembic", golden["langgraph"]["schema"], new["langgraph"]["schema"]
    )
    assert_equal("langgraph relations: old runner", golden["langgraph"], old["langgraph"])
    assert_equal("extensions and default ACLs", golden["extensions"], new["extensions"])
    assert new["default_acl"] == golden["default_acl"] == []


def test_alembic_records_the_head_revision_in_the_rag_schema(pg_rebuilt: PgUrls) -> None:
    build_with_alembic(pg_rebuilt.admin)
    with psycopg.connect(pg_rebuilt.admin) as conn:
        rows = conn.execute("SELECT version_num FROM rag.alembic_version").fetchall()
    assert rows == [("0002",)]


def test_stopping_at_0001_is_detected_as_different_from_the_golden(pg_rebuilt: PgUrls) -> None:
    """The comparison can fail: 0001 alone still has the old two-argument sweep function."""
    build_with_alembic(pg_rebuilt.admin, "0001")
    lines = diff_snapshots(load_golden()["rag"], take_snapshot(pg_rebuilt.admin)["rag"])
    assert lines, "0001 and 0002 produced the same schema: the golden cannot see the hardening"
    assert all(line.startswith("functions.") for line in lines), lines
    assert any(FUNCTION in line for line in lines)


def test_downgrade_is_refused_and_leaves_the_database_untouched(pg_rebuilt: PgUrls) -> None:
    build_with_alembic(pg_rebuilt.admin)
    engine = create_engine(
        "postgresql+psycopg://",
        creator=lambda: psycopg.connect(pg_rebuilt.admin),
        poolclass=NullPool,
    )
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
        "traces",
        "feedback",
        "eval_examples",
        "episodes",
    }
    for name, relation in rag["relations"].items():
        if relation["kind"] != "r":
            continue
        assert relation["force_rls"] is False  # ENABLE only: the definer sweep depends on it
        assert relation["rls"] is (name in tenant_tables)
    (function,) = rag["functions"].values()
    assert function["security_definer"] is True
    assert function["config"] == ["search_path=pg_catalog, pg_temp"]
    assert function["acl"] == ["rag_owner:EXECUTE", "rag_runtime:EXECUTE"]  # PUBLIC revoked


# --- env.py error branches (no database) ---


def _run_env(config: Config) -> None:
    script = ScriptDirectory.from_config(config)
    with EnvironmentContext(config, script, fn=lambda rev, context: []):
        script.run_env()


def test_env_refuses_a_missing_connection() -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(migrations.__file__).parent))
    with pytest.raises(RuntimeError, match="no connection supplied"):
        _run_env(config)


def test_env_refuses_offline_mode() -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(migrations.__file__).parent))
    script = ScriptDirectory.from_config(config)
    with pytest.raises(RuntimeError, match="offline"):
        with EnvironmentContext(config, script, fn=lambda rev, context: [], as_sql=True):
            script.run_env()
