"""Row-level security and grants on the lexical tables (chunk_parents, chunk_terms,
chunk_identifiers) as the runtime role, exercised by statements WITHOUT a tenant filter."""

import psycopg
import pytest
from psycopg import errors

from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

TABLES = ("chunk_parents", "chunk_terms", "chunk_identifiers")
INSERTS = {
    "chunk_parents": "INSERT INTO rag.chunk_parents (tenant_id, doc_id, parent_id, text) "
    "VALUES (%s, 'd1', 'p2', 'x')",
    "chunk_terms": "INSERT INTO rag.chunk_terms (tenant_id, doc_id, chunk_id, term, tf) "
    "VALUES (%s, 'd1', 'c1', 'other', 1)",
    "chunk_identifiers": "INSERT INTO rag.chunk_identifiers "
    "(tenant_id, doc_id, chunk_id, kind, value, count) VALUES (%s, 'd1', 'c1', 'k', 'v2', 1)",
}


def app_connection(app: str, tenant: str | None) -> psycopg.Connection:
    """A runtime-role connection in a transaction scoped to `tenant` (None: no tenant set)."""
    conn = psycopg.connect(app)
    if tenant is not None:
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant,))
    return conn


def seed(urls: PgUrls) -> None:
    """Two tenants, each with one document, parent, chunk, term and identifier row."""
    with psycopg.connect(urls.admin, autocommit=True) as admin:
        for tenant in ("t1", "t2"):
            admin.execute(
                "INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "
                "source_name, embedding_model, embedding_dim, chunk_count, created_at, "
                "updated_at) VALUES (%s, 'd1', 'u', 'internal', 's', 'm', 3, 1, now(), now())",
                (tenant,),
            )
            admin.execute(
                "INSERT INTO rag.chunks (tenant_id, doc_id, chunk_id, text, embedding, "
                "embedding_model, embedding_dim) VALUES (%s, 'd1', 'c1', 'hello', '[1,2,3]', "
                "'m', 3)",
                (tenant,),
            )
    for tenant in ("t1", "t2"):  # the repository's posting insert is a stub: direct SQL in-tenant
        with app_connection(urls.app, tenant) as conn:
            conn.execute(
                "INSERT INTO rag.chunk_parents (tenant_id, doc_id, parent_id, text) "
                "VALUES (%s, 'd1', 'p1', 'parent')",
                (tenant,),
            )
            conn.execute(
                "INSERT INTO rag.chunk_terms (tenant_id, doc_id, chunk_id, term, tf) "
                "VALUES (%s, 'd1', 'c1', 'hello', 1)",
                (tenant,),
            )
            conn.execute(
                "INSERT INTO rag.chunk_identifiers (tenant_id, doc_id, chunk_id, kind, value, "
                "count) VALUES (%s, 'd1', 'c1', 'k', 'v1', 1)",
                (tenant,),
            )


def admin_count(urls: PgUrls, table: str) -> int:
    with psycopg.connect(urls.admin) as conn:
        return conn.execute(f"SELECT count(*) FROM rag.{table}").fetchone()[0]  # noqa: S608


@pytest.mark.parametrize("table", TABLES)
def test_no_tenant_context_sees_nothing(pg_clean: PgUrls, table: str) -> None:
    seed(pg_clean)
    for tenant in (None, ""):
        with app_connection(pg_clean.app, tenant) as conn:
            assert conn.execute(f"SELECT count(*) FROM rag.{table}").fetchone()[0] == 0  # noqa: S608
            assert conn.execute(f"DELETE FROM rag.{table}").rowcount == 0  # noqa: S608
    assert admin_count(pg_clean, table) == 2


@pytest.mark.parametrize("table", TABLES)
def test_a_tenant_sees_only_its_own_rows(pg_clean: PgUrls, table: str) -> None:
    seed(pg_clean)
    for tenant in ("t1", "t2"):
        with app_connection(pg_clean.app, tenant) as conn:
            rows = conn.execute(f"SELECT tenant_id FROM rag.{table}").fetchall()  # noqa: S608
        assert rows == [(tenant,)]
    with app_connection(pg_clean.app, "t3") as conn:
        assert conn.execute(f"SELECT count(*) FROM rag.{table}").fetchone()[0] == 0  # noqa: S608


@pytest.mark.parametrize("table", TABLES)
def test_cross_tenant_insert_is_refused(pg_clean: PgUrls, table: str) -> None:
    seed(pg_clean)
    with pytest.raises(errors.InsufficientPrivilege):
        with app_connection(pg_clean.app, "t2") as conn:
            conn.execute(INSERTS[table], ("t1",))
    assert admin_count(pg_clean, table) == 2


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE rag.chunk_parents SET text = 'rewritten'",
        "UPDATE rag.chunk_terms SET tf = 99",
        "UPDATE rag.chunk_identifiers SET count = 99",
    ],
)
def test_the_runtime_role_cannot_update_postings(pg_clean: PgUrls, statement: str) -> None:
    seed(pg_clean)
    with pytest.raises(errors.InsufficientPrivilege):
        with app_connection(pg_clean.app, "t1") as conn:
            conn.execute(statement)


@pytest.mark.parametrize("table", TABLES)
def test_delete_only_affects_the_scoped_tenant(pg_clean: PgUrls, table: str) -> None:
    seed(pg_clean)
    with app_connection(pg_clean.app, "t1") as conn:
        assert conn.execute(f"DELETE FROM rag.{table}").rowcount == 1  # noqa: S608
    with psycopg.connect(pg_clean.admin) as conn:
        rows = conn.execute(f"SELECT tenant_id FROM rag.{table}").fetchall()  # noqa: S608
    assert rows == [("t2",)]
