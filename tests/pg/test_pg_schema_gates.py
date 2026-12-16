"""Schema gates against the migrated test database (needs Docker: -m postgres)."""

import psycopg
import pytest
from psycopg import errors

from rag_harness_service.repositories.base import (
    INGEST_INTERRUPTED_ERROR,
    MIN_STALE_LEASE_SECONDS,
)
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

UNSCOPED_TABLES = {"feature_flags", "alembic_version"}
TENANT_TABLES = {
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


def _admin_rows(urls: PgUrls, query: str, params: tuple | None = None) -> list[tuple]:
    with psycopg.connect(urls.admin) as conn:
        return conn.execute(query, params).fetchall()


def test_every_tenant_table_has_rls_and_a_policy(pg_migrated: PgUrls) -> None:
    tables = _admin_rows(
        pg_migrated,
        "SELECT c.relname, c.relrowsecurity, "
        "  EXISTS (SELECT 1 FROM pg_policy p WHERE p.polrelid = c.oid "
        "          AND p.polname = 'tenant_isolation'), "
        "  EXISTS (SELECT 1 FROM pg_attribute a WHERE a.attrelid = c.oid "
        "          AND a.attname = 'tenant_id' AND NOT a.attisdropped) "
        "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'rag' AND c.relkind IN ('r', 'p')",
    )
    by_name = {name: (rls, policy, has_tenant) for name, rls, policy, has_tenant in tables}
    assert {n for n, (_, _, has) in by_name.items() if has} == TENANT_TABLES
    for name in TENANT_TABLES:
        rls, policy, _ = by_name[name]
        assert rls, f"{name}: row level security is off"
        assert policy, f"{name}: no tenant_isolation policy"
    assert {n for n, (_, _, has) in by_name.items() if not has} <= UNSCOPED_TABLES


ACCESS_METHODS_SQL = (
    "SELECT c.relname, am.amname FROM pg_index i "
    "JOIN pg_class c ON c.oid = i.indexrelid "
    "JOIN pg_namespace n ON n.oid = c.relnamespace "
    "JOIN pg_am am ON am.oid = c.relam "
    "WHERE n.nspname = 'rag'"
)


def non_btree_indexes(rows: list[tuple]) -> list[tuple]:
    return [(name, method) for name, method in rows if method != "btree"]


def test_every_index_in_the_rag_schema_is_a_btree(pg_migrated: PgUrls) -> None:
    """Search is exact (filter-before-rank): no hnsw, ivfflat, bm25, gin or any other access
    method may appear, because an approximate or corpus-wide index can leak hidden rows."""
    rows = _admin_rows(pg_migrated, ACCESS_METHODS_SQL)
    assert len(rows) >= 10, "the gate saw too few indexes: is the schema migrated?"
    assert non_btree_indexes(rows) == []


def test_the_access_method_gate_names_a_non_btree_index() -> None:
    assert non_btree_indexes([("a", "btree"), ("b", "hnsw"), ("c", "gin")]) == [
        ("b", "hnsw"),
        ("c", "gin"),
    ]


def test_the_access_method_gate_sees_a_real_non_btree_index(pg_clean: PgUrls) -> None:
    """The query itself can fail: a GIN index built inside a rolled-back transaction shows up."""
    with psycopg.connect(pg_clean.admin) as conn:
        conn.execute("CREATE INDEX probe_gin ON rag.chunks USING gin (metadata)")
        rows = conn.execute(ACCESS_METHODS_SQL).fetchall()
        conn.rollback()
    assert ("probe_gin", "gin") in non_btree_indexes(rows)


def test_app_role_cannot_create_in_our_schemas(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.app) as conn:
        for schema in ("rag", "langgraph", "public"):
            (can_create,) = conn.execute(
                "SELECT has_schema_privilege(current_user, %s, 'CREATE')", (schema,)
            ).fetchone()
            assert not can_create, f"app role can CREATE in schema {schema}"


def test_app_role_is_not_privileged_or_an_owner(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.app) as conn:
        superuser, bypass_rls = conn.execute(
            "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
        assert not superuser and not bypass_rls
        owners = conn.execute(
            "SELECT DISTINCT c.relowner::regrole::text FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname IN ('rag', 'langgraph') AND c.relkind IN ('r', 'p', 'S')"
        ).fetchall()
        assert owners, "no tables found: was the schema migrated?"
        for (owner,) in owners:
            (is_member,) = conn.execute(
                "SELECT pg_has_role(current_user, %s, 'MEMBER')", (owner,)
            ).fetchone()
            assert not is_member, f"app role is a member of table owner {owner}"


async def test_row_level_security_isolates_tenants(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    with psycopg.connect(pg_clean.admin, autocommit=True) as admin:
        admin.execute(
            "INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "
            "source_name, embedding_model, embedding_dim, chunk_count, created_at, updated_at) "
            "VALUES ('t1', 'd1', 'u', 'internal', 's.txt', 'm', 3, 1, now(), now())"
        )
        admin.execute(
            "INSERT INTO rag.chunks (tenant_id, doc_id, chunk_id, text, embedding, "
            "embedding_model, embedding_dim) "
            "VALUES ('t1', 'd1', 'c1', 'hello', '[1,2,3]', 'm', 3)"
        )

    # outside tenant_tx: the setting is unset, so nothing matches (fail closed)
    async with pg_db.global_tx() as cur:
        await cur.execute("SELECT count(*) AS n FROM rag.documents")
        assert (await cur.fetchone())["n"] == 0
        await cur.execute("SELECT count(*) AS n FROM rag.chunks")
        assert (await cur.fetchone())["n"] == 0

    async with pg_db.tenant_tx("t2") as cur:  # no WHERE clause on purpose
        await cur.execute("SELECT count(*) AS n FROM rag.documents")
        assert (await cur.fetchone())["n"] == 0
        await cur.execute("SELECT count(*) AS n FROM rag.chunks")
        assert (await cur.fetchone())["n"] == 0

    async with pg_db.tenant_tx("t1") as cur:
        await cur.execute("SELECT count(*) AS n FROM rag.documents")
        assert (await cur.fetchone())["n"] == 1
        await cur.execute("SELECT count(*) AS n FROM rag.chunks")
        assert (await cur.fetchone())["n"] == 1


async def test_with_check_refuses_a_cross_tenant_write(pg_db: PostgresDatabase) -> None:
    with pytest.raises(errors.InsufficientPrivilege):
        async with pg_db.tenant_tx("t1") as cur:
            await cur.execute(
                "INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "
                "source_name, embedding_model, embedding_dim, chunk_count, created_at, "
                "updated_at) VALUES ('t2', 'd1', 'u', 'internal', 's', 'm', 3, 1, now(), now())"
            )


async def test_tenant_setting_does_not_leak_across_pooled_connections(
    pg_db: PostgresDatabase,
) -> None:
    async with pg_db.tenant_tx("t1"):
        pass
    async with pg_db.global_tx() as cur:  # the same pooled connection is reused here
        await cur.execute("SELECT nullif(current_setting('app.tenant_id', true), '') AS t")
        assert (await cur.fetchone())["t"] is None


async def test_app_role_cannot_update_or_delete_traces(pg_db: PostgresDatabase) -> None:
    with pytest.raises(errors.InsufficientPrivilege):
        async with pg_db.tenant_tx("t1") as cur:
            await cur.execute("UPDATE rag.traces SET answer = 'x'")
    with pytest.raises(errors.InsufficientPrivilege):
        async with pg_db.tenant_tx("t1") as cur:
            await cur.execute("DELETE FROM rag.traces")


async def test_sweep_function_is_the_only_cross_tenant_path(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    with psycopg.connect(pg_clean.admin, autocommit=True) as admin:
        for tenant in ("t1", "t2"):
            admin.execute(
                "INSERT INTO rag.ingest_jobs (tenant_id, job_id, user_id, doc_id, source_name, "
                "classification, status, created_at, updated_at, lease_at) "
                "VALUES (%s, 'j', 'u', 'd', 's', 'internal', 'running', now(), now(), "
                "now() - interval '1 hour')",
                (tenant,),
            )
    async with pg_db.global_tx() as cur:
        await cur.execute("SELECT rag.fail_stale_ingest_jobs(300) AS n")
        assert (await cur.fetchone())["n"] == 2
    async with pg_db.tenant_tx("t1") as cur:
        await cur.execute("SELECT status, error FROM rag.ingest_jobs")
        assert await cur.fetchall() == [{"status": "failed", "error": INGEST_INTERRUPTED_ERROR}]


async def test_sweep_function_has_no_caller_chosen_error_text_or_tiny_lease(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    """The cross-tenant write takes ONE parameter: the old (lease, error) overload is gone, so a
    caller can neither pick the stored text nor, with a 0 or negative lease, fail live jobs."""
    with psycopg.connect(pg_clean.admin, autocommit=True) as admin:
        admin.execute(
            "INSERT INTO rag.ingest_jobs (tenant_id, job_id, user_id, doc_id, source_name, "
            "classification, status, created_at, updated_at) "
            "VALUES ('t1', 'fresh', 'u', 'd', 's', 'internal', 'running', now(), now())"
        )
    async with pg_db.global_tx() as cur:
        with pytest.raises(errors.UndefinedFunction):  # the two-argument overload was dropped
            await cur.execute("SELECT rag.fail_stale_ingest_jobs(300, 'attacker text') AS n")
    for lease in (0, -1, -1e9, float("nan"), None):
        async with pg_db.global_tx() as cur:
            await cur.execute(
                "SELECT rag.fail_stale_ingest_jobs(%s::double precision) AS n", (lease,)
            )
            assert (await cur.fetchone())["n"] == 0, f"lease {lease} failed a live job"
    async with pg_db.tenant_tx("t1") as cur:
        await cur.execute("SELECT status FROM rag.ingest_jobs WHERE job_id = 'fresh'")
        assert (await cur.fetchone())["status"] == "running"


def test_sweep_function_is_definer_pinned_and_granted_to_the_runtime_role_only(
    pg_migrated: PgUrls,
) -> None:
    rows = _admin_rows(
        pg_migrated,
        "SELECT p.prosecdef, p.proconfig, p.proowner::regrole::text, "
        "       has_function_privilege('rag_runtime', p.oid, 'EXECUTE'), "
        "       has_function_privilege('public', p.oid, 'EXECUTE'), "
        "       pg_get_function_identity_arguments(p.oid), p.prosrc "
        "FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
        "WHERE n.nspname = 'rag' AND p.proname = 'fail_stale_ingest_jobs'",
    )
    assert len(rows) == 1, "exactly one fail_stale_ingest_jobs overload may exist"
    secdef, config, owner, runtime_can, public_can, arguments, source = rows[0]
    assert secdef and runtime_can and not public_can
    assert config == ["search_path=pg_catalog, pg_temp"]
    assert owner != "rag_app" and arguments == "p_lease_seconds double precision"
    assert INGEST_INTERRUPTED_ERROR in source, "SQL text drifted from INGEST_INTERRUPTED_ERROR"
    assert "greatest(coalesce(nullif(p_lease_seconds, 'NaN'::double precision), 30), 30)" in source
    assert MIN_STALE_LEASE_SECONDS == 30.0


async def test_chunk_dimension_check_and_collation(pg_clean: PgUrls) -> None:
    with psycopg.connect(pg_clean.admin, autocommit=True) as admin:
        admin.execute(
            "INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "
            "source_name, embedding_model, embedding_dim, chunk_count, created_at, updated_at) "
            "VALUES ('t1', 'd1', 'u', 'internal', 's', 'm', 3, 1, now(), now())"
        )
        with pytest.raises(errors.CheckViolation):  # vector_dims(embedding) <> embedding_dim
            admin.execute(
                "INSERT INTO rag.chunks (tenant_id, doc_id, chunk_id, text, embedding, "
                "embedding_model, embedding_dim) VALUES ('t1', 'd1', 'c', 'x', '[1,2]', 'm', 3)"
            )
        for chunk_id in ("a-1", "A-1", "a_1", "B"):
            admin.execute(
                "INSERT INTO rag.chunks (tenant_id, doc_id, chunk_id, text, embedding, "
                "embedding_model, embedding_dim) VALUES ('t1', 'd1', %s, 'x', '[1,2,3]', 'm', 3)",
                (chunk_id,),
            )
        ordered = [
            row[0]
            for row in admin.execute("SELECT chunk_id FROM rag.chunks ORDER BY chunk_id").fetchall()
        ]
    assert ordered == sorted(ordered) == ["A-1", "B", "a-1", "a_1"]  # C collation = Python order
