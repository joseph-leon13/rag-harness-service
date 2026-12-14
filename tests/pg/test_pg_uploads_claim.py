"""Behaviour of migration 0003's SQL against real Postgres: the claim function, the sweep's upload
cleanup, and row-level security on rag.ingest_uploads exercised by UNFILTERED statements.

The golden snapshot pins the function text and the grants; these tests pin what the SQL DOES, so a
mutation that changes behaviour fails here even if someone regenerates the golden with it.
(Ported from the independent review's probes of KHI-1497 slice A.)
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from psycopg import errors

from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

SHA = hashlib.sha256(b"x").hexdigest()
CLAIM_SQL = (
    "SELECT tenant_id, job_id FROM rag.claim_stale_ingest_jobs("
    "%s::double precision, %s::integer, %s::integer)"
)


def seed(admin, tenant, job_id, *, age_s=3600, status="running", upload=True, rc=0) -> None:
    """A job whose lease is `age_s` seconds old, with (or without) a stored upload."""
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO rag.ingest_jobs (tenant_id, job_id, user_id, doc_id, source_name, "
            "classification, status, created_at, updated_at, lease_at) VALUES "
            "(%s, %s, 'u', 'd', 's', 'internal', %s, now(), now(), "
            "now() - make_interval(secs => %s))",
            (tenant, job_id, status, age_s),
        )
        if upload:
            conn.execute(
                "INSERT INTO rag.ingest_uploads (tenant_id, job_id, content, content_sha256, "
                "submitter_clearance, submitter_roles, recovery_count) VALUES "
                "(%s, %s, %s, %s, 'internal', ARRAY['w'], %s)",
                (tenant, job_id, b"secret-" + job_id.encode(), SHA, rc),
            )


def claim(app, lease=300, max_recoveries=2, limit=10) -> list[tuple[str, str]]:
    with psycopg.connect(app, autocommit=True) as conn:
        return conn.execute(CLAIM_SQL, (lease, max_recoveries, limit)).fetchall()


def sweep(app, lease=300) -> int:
    with psycopg.connect(app, autocommit=True) as conn:
        sql = "SELECT rag.fail_stale_ingest_jobs(%s::double precision)"
        return conn.execute(sql, (lease,)).fetchone()[0]


def recovery_count(admin, tenant, job_id) -> int | None:
    """None when the upload row is gone."""
    with psycopg.connect(admin) as conn:
        row = conn.execute(
            "SELECT recovery_count FROM rag.ingest_uploads WHERE tenant_id = %s AND job_id = %s",
            (tenant, job_id),
        ).fetchone()
    return None if row is None else row[0]


def job_row(admin, tenant, job_id) -> tuple[str, str | None, bool]:
    """(status, error, lease refreshed within the last 5 seconds)."""
    with psycopg.connect(admin) as conn:
        return conn.execute(
            "SELECT status, error, lease_at > now() - interval '5 seconds' FROM rag.ingest_jobs "
            "WHERE tenant_id = %s AND job_id = %s",
            (tenant, job_id),
        ).fetchone()


def age_all_leases(admin) -> None:
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.ingest_jobs SET lease_at = now() - interval '1 hour'")


def app_connection(app, tenant):
    """A runtime-role connection in a transaction scoped to `tenant` (None: no tenant set)."""
    conn = psycopg.connect(app)
    if tenant is not None:
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant,))
    return conn


# --- claim ---


def test_concurrent_claimers_never_double_claim(pg_clean: PgUrls) -> None:
    total = 90
    for i in range(total):
        seed(pg_clean.admin, f"t{i % 3}", f"j{i:04d}", age_s=3600 + i)

    def worker(_: int) -> list[tuple[str, str]]:
        got: list[tuple[str, str]] = []
        empties = 0
        while empties < 2:
            rows = claim(pg_clean.app, 300, 5, 7)
            empties = 0 if rows else empties + 1
            got.extend(rows)
        return got

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(6)))
    flat = [key for part in results for key in part]

    assert len(flat) == len(set(flat)) == total
    with psycopg.connect(pg_clean.admin) as conn:
        counts = conn.execute(
            "SELECT recovery_count, count(*) FROM rag.ingest_uploads GROUP BY 1"
        ).fetchall()
        statuses = conn.execute(
            "SELECT status, count(*) FROM rag.ingest_jobs GROUP BY 1"
        ).fetchall()
    assert counts == [(1, total)]
    assert statuses == [("queued", total)]


def test_only_claimed_rows_are_bumped_and_the_limit_is_exact(pg_clean: PgUrls) -> None:
    for i in range(20):
        seed(pg_clean.admin, "t1", f"j{i:02d}", age_s=3600 + i)
    seed(pg_clean.admin, "t1", "fresh", age_s=1)
    seed(pg_clean.admin, "t1", "capped", age_s=9999, rc=2)

    assert len(claim(pg_clean.app, 300, 2, 5)) == 5

    with psycopg.connect(pg_clean.admin) as conn:
        sql = "SELECT count(*) FROM rag.ingest_uploads WHERE recovery_count = 1"
        assert conn.execute(sql).fetchone()[0] == 5
    assert recovery_count(pg_clean.admin, "t1", "fresh") == 0
    assert recovery_count(pg_clean.admin, "t1", "capped") == 2


def test_claim_takes_the_oldest_leases_across_tenants_and_resets_the_row(pg_clean: PgUrls) -> None:
    seed(pg_clean.admin, "ta", "zz-oldest", age_s=9000)
    seed(pg_clean.admin, "tb", "aa-newer", age_s=5000)
    seed(pg_clean.admin, "tc", "mm-newest", age_s=4000)
    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.ingest_jobs SET error = 'old error' WHERE job_id = 'zz-oldest'")

    rows = claim(pg_clean.app, 300, 2, 2)

    assert sorted(rows) == [("ta", "zz-oldest"), ("tb", "aa-newer")]
    assert rows == sorted(rows, key=lambda key: key[1])  # returned in job_id order
    assert job_row(pg_clean.admin, "ta", "zz-oldest") == ("queued", None, True)
    assert job_row(pg_clean.admin, "tc", "mm-newest")[0] == "running"


def test_claim_skips_uploadless_and_terminal_jobs_and_the_sweep_fails_the_rest(
    pg_clean: PgUrls,
) -> None:
    seed(pg_clean.admin, "t1", "orphan", upload=False)
    seed(pg_clean.admin, "t1", "failed", status="failed")
    seed(pg_clean.admin, "t1", "done", status="completed")

    assert claim(pg_clean.app) == []
    assert sweep(pg_clean.app) == 1  # only the orphan

    assert job_row(pg_clean.admin, "t1", "orphan")[0] == "failed"
    assert recovery_count(pg_clean.admin, "t1", "failed") is None
    assert recovery_count(pg_clean.admin, "t1", "done") is None


def test_an_exhausted_job_is_failed_by_the_sweep_and_its_bytes_deleted(pg_clean: PgUrls) -> None:
    seed(pg_clean.admin, "t1", "j1")
    for expected in (1, 2):
        assert claim(pg_clean.app, 300, 2, 10) == [("t1", "j1")]
        assert recovery_count(pg_clean.admin, "t1", "j1") == expected
        age_all_leases(pg_clean.admin)

    assert claim(pg_clean.app, 300, 2, 10) == []
    assert sweep(pg_clean.app) == 1
    assert job_row(pg_clean.admin, "t1", "j1")[0] == "failed"
    assert recovery_count(pg_clean.admin, "t1", "j1") is None


def test_the_sweep_deletes_uploads_of_terminal_jobs_only(pg_clean: PgUrls) -> None:
    seed(pg_clean.admin, "t1", "failed", status="failed")
    seed(pg_clean.admin, "t2", "done", status="completed")
    seed(pg_clean.admin, "t1", "live", age_s=1)
    seed(pg_clean.admin, "t1", "queued", status="queued", age_s=1)

    assert sweep(pg_clean.app) == 0

    assert recovery_count(pg_clean.admin, "t1", "failed") is None
    assert recovery_count(pg_clean.admin, "t2", "done") is None
    assert recovery_count(pg_clean.admin, "t1", "live") == 0
    assert recovery_count(pg_clean.admin, "t1", "queued") == 0


def test_a_claimed_job_survives_an_immediate_sweep(pg_clean: PgUrls) -> None:
    seed(pg_clean.admin, "t1", "j1")
    assert claim(pg_clean.app) == [("t1", "j1")]
    assert sweep(pg_clean.app) == 0
    assert job_row(pg_clean.admin, "t1", "j1")[0] == "queued"
    assert recovery_count(pg_clean.admin, "t1", "j1") == 1


@pytest.mark.parametrize("lease", [0, -5, -1e9, float("nan"), None])
def test_a_tiny_or_invalid_lease_is_floored_at_30_seconds(pg_clean: PgUrls, lease) -> None:
    seed(pg_clean.admin, "t1", "fresh", age_s=10)
    assert claim(pg_clean.app, lease) == []
    assert sweep(pg_clean.app, lease) == 0
    assert recovery_count(pg_clean.admin, "t1", "fresh") == 0

    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.ingest_jobs SET lease_at = now() - interval '40 seconds'")
    assert claim(pg_clean.app, lease) == [("t1", "fresh")]


@pytest.mark.parametrize(
    ("max_recoveries", "expected_claims"),
    [(0, 1), (-3, 1), (None, 1), (1, 1), (5, 5), (10, 10), (99, 10), (1000, 10)],
)
def test_max_recoveries_is_clamped_to_1_through_10(
    pg_clean: PgUrls, max_recoveries, expected_claims
) -> None:
    seed(pg_clean.admin, "t1", "j1")
    claims = 0
    for _ in range(15):
        age_all_leases(pg_clean.admin)
        if not claim(pg_clean.app, 300, max_recoveries, 10):
            break
        claims += 1
    assert claims == expected_claims


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(0, 1), (-4, 1), (None, 1), (3, 3), (100, 100), (150, 100), (1000, 100)],
)
def test_limit_is_clamped_to_1_through_100(pg_clean: PgUrls, limit, expected) -> None:
    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO rag.ingest_jobs (tenant_id, job_id, user_id, doc_id, source_name, "
            "classification, status, created_at, updated_at, lease_at) "
            "SELECT 't1', 'j' || g, 'u', 'd', 's', 'internal', 'running', now(), now(), "
            "now() - make_interval(secs => 3600 + g) FROM generate_series(1, 120) g"
        )
        conn.execute(
            "INSERT INTO rag.ingest_uploads (tenant_id, job_id, content, content_sha256, "
            "submitter_clearance, submitter_roles) "
            "SELECT tenant_id, job_id, 'x'::bytea, %s, 'internal', ARRAY['w'] "
            "FROM rag.ingest_jobs",
            (SHA,),
        )
    assert len(claim(pg_clean.app, 300, 2, limit)) == expected


# --- row-level security exercised by statements WITHOUT a tenant filter ---


def test_unfiltered_statements_see_only_the_scoped_tenant(pg_clean: PgUrls) -> None:
    seed(pg_clean.admin, "t1", "j1")

    with app_connection(pg_clean.app, "t2") as conn:
        assert conn.execute("SELECT count(*) FROM rag.ingest_uploads").fetchone()[0] == 0
        assert conn.execute("DELETE FROM rag.ingest_uploads").rowcount == 0
    for tenant in (None, ""):  # no tenant context fails closed
        with app_connection(pg_clean.app, tenant) as conn:
            assert conn.execute("SELECT count(*) FROM rag.ingest_uploads").fetchone()[0] == 0
            assert conn.execute("DELETE FROM rag.ingest_uploads").rowcount == 0
    with pytest.raises(errors.InsufficientPrivilege):
        with app_connection(pg_clean.app, "t2") as conn:
            conn.execute(
                "INSERT INTO rag.ingest_uploads (tenant_id, job_id, content, content_sha256, "
                "submitter_clearance, submitter_roles) "
                "VALUES ('t1', 'j9', 'x', %s, 'internal', ARRAY[]::text[])",
                (SHA,),
            )
    with app_connection(pg_clean.app, "t1") as conn:
        assert conn.execute("SELECT count(*) FROM rag.ingest_uploads").fetchone()[0] == 1
    assert recovery_count(pg_clean.admin, "t1", "j1") == 0


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE rag.ingest_uploads SET recovery_count = 0",
        "UPDATE rag.ingest_uploads SET submitter_roles = ARRAY['admin']",
        "TRUNCATE rag.ingest_uploads",
        "ALTER TABLE rag.ingest_uploads DISABLE ROW LEVEL SECURITY",
    ],
)
def test_the_runtime_role_cannot_rewrite_or_bypass_its_own_uploads(
    pg_clean: PgUrls, statement: str
) -> None:
    """No UPDATE grant: the recovery cap and the submitter snapshot a resumed job trusts can only
    change inside the definer function."""
    seed(pg_clean.admin, "t1", "j1")
    with pytest.raises(errors.InsufficientPrivilege):
        with app_connection(pg_clean.app, "t1") as conn:
            conn.execute(statement)


def test_each_definer_function_has_exactly_one_overload(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.admin) as conn:
        rows = conn.execute(
            "SELECT p.proname FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'rag' ORDER BY 1"
        ).fetchall()
    assert [name for (name,) in rows] == ["claim_stale_ingest_jobs", "fail_stale_ingest_jobs"]


def test_the_same_job_id_in_two_tenants_never_crosses(pg_clean: PgUrls) -> None:
    """The sweep and the claim join on (tenant_id, job_id), never on job_id alone."""
    seed(pg_clean.admin, "ta", "same", status="failed")
    seed(pg_clean.admin, "tb", "same", age_s=1)  # live in tenant B
    seed(pg_clean.admin, "tc", "same", age_s=3600)  # stale in tenant C

    assert claim(pg_clean.app) == [("tc", "same")]
    assert recovery_count(pg_clean.admin, "tb", "same") == 0
    assert recovery_count(pg_clean.admin, "tc", "same") == 1

    assert sweep(pg_clean.app) == 0  # C was just claimed (fresh lease), B is live
    assert recovery_count(pg_clean.admin, "ta", "same") is None
    assert recovery_count(pg_clean.admin, "tb", "same") == 0
    assert recovery_count(pg_clean.admin, "tc", "same") == 1


def test_oldest_first_does_not_depend_on_insertion_order(pg_clean: PgUrls) -> None:
    seed(pg_clean.admin, "t1", "newer", age_s=4000)
    seed(pg_clean.admin, "t1", "newest", age_s=3600)
    seed(pg_clean.admin, "t1", "oldest", age_s=9000)  # inserted last

    assert claim(pg_clean.app, 300, 2, 1) == [("t1", "oldest")]


def test_public_has_no_privilege_on_uploads(pg_migrated: PgUrls) -> None:
    with psycopg.connect(pg_migrated.admin) as conn:
        for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            granted = conn.execute(
                "SELECT has_table_privilege('public', 'rag.ingest_uploads', %s)", (privilege,)
            ).fetchone()[0]
            assert granted is False, privilege
