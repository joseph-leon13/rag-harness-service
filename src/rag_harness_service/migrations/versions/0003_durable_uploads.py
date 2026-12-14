"""0003_durable_uploads: store an accepted upload's raw bytes so a restarted service can resume.

FROZEN. Never edit once merged: add a new revision. Imports only alembic and sqlalchemy.

A new `rag.ingest_uploads` table holds the raw bytes (and a submitter snapshot) for a queued or
running job, scoped by the same RLS policy and grants as every tenant table. Deletion on terminal
state is a backstop inside the redefined sweep, and a second SECURITY DEFINER function,
`claim_stale_ingest_jobs`, returns only the (tenant_id, job_id) keys of stale recoverable jobs so a
restarted service can resume them without any content crossing tenants.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

CLASSIFICATIONS = "('public','internal','confidential','restricted')"

POLICY = (
    "USING (tenant_id = current_setting('app.tenant_id', true)) "
    "WITH CHECK (tenant_id = current_setting('app.tenant_id', true))"
)

# SQL at column 0 on purpose: the text between the dollar quotes is stored verbatim as prosrc.
# The body is the 0002 sweep PLUS deleting the upload of every job it just failed (and of any other
# terminal job), so a crash between the status write and the upload delete cannot leak bytes.
SWEEP_FUNCTION = """
CREATE FUNCTION rag.fail_stale_ingest_jobs(p_lease_seconds double precision)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  n integer;
  v_lease double precision;
BEGIN
  -- NULL and NaN fall back to the floor too (greatest() ignores NULL; NaN would sort above 30).
  v_lease := greatest(coalesce(nullif(p_lease_seconds, 'NaN'::double precision), 30), 30);
  UPDATE rag.ingest_jobs
     SET status = 'failed',
         error = 'INGEST_INTERRUPTED: the service stopped before this job finished; submit the document again',
         updated_at = pg_catalog.now(),
         lease_at = pg_catalog.now()
   WHERE status IN ('queued','running')
     AND lease_at <= pg_catalog.now() - pg_catalog.make_interval(secs => v_lease);
  GET DIAGNOSTICS n = ROW_COUNT;
  DELETE FROM rag.ingest_uploads u
   USING rag.ingest_jobs j
   WHERE j.tenant_id = u.tenant_id
     AND j.job_id = u.job_id
     AND j.status IN ('failed','completed');
  RETURN n;
END $$
"""

# SQL at column 0 on purpose: the text between the dollar quotes is stored verbatim as prosrc.
# Every call is qualified with pg_catalog; column names are table-aliased so the plpgsql OUT parameter
# names tenant_id/job_id never shadow them.
CLAIM_FUNCTION = """
CREATE FUNCTION rag.claim_stale_ingest_jobs(p_lease_seconds double precision, p_max_recoveries integer, p_limit integer)
RETURNS TABLE(tenant_id text, job_id text)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  v_lease double precision;
  v_max integer;
  v_limit integer;
BEGIN
  -- NULL and NaN fall back to the floor too (greatest() ignores NULL; NaN would sort above 30).
  v_lease := greatest(coalesce(nullif(p_lease_seconds, 'NaN'::double precision), 30), 30);
  v_max := least(greatest(coalesce(p_max_recoveries, 1), 1), 10);
  v_limit := least(greatest(coalesce(p_limit, 1), 1), 100);
  RETURN QUERY
  WITH keys AS (
    SELECT j.tenant_id AS t, j.job_id AS i
      FROM rag.ingest_jobs j
      JOIN rag.ingest_uploads u ON (u.tenant_id, u.job_id) = (j.tenant_id, j.job_id)
     WHERE j.status IN ('queued','running')
       AND j.lease_at <= pg_catalog.now() - pg_catalog.make_interval(secs => v_lease)
       AND u.recovery_count < v_max
     ORDER BY j.lease_at
     LIMIT v_limit
       FOR UPDATE OF j SKIP LOCKED
  ),
  claimed AS (
    UPDATE rag.ingest_jobs j
       SET status = 'queued',
           error = NULL,
           updated_at = pg_catalog.now(),
           lease_at = pg_catalog.now()
      FROM keys k
     WHERE j.tenant_id = k.t AND j.job_id = k.i
    RETURNING k.t, k.i
  ),
  bumped AS (
    UPDATE rag.ingest_uploads u
       SET recovery_count = recovery_count + 1
      FROM claimed c
     WHERE u.tenant_id = c.t AND u.job_id = c.i
    RETURNING c.t, c.i
  )
  SELECT c.t, c.i FROM bumped c ORDER BY c.i;
END $$
"""


def upgrade() -> None:
    op.create_table(
        "ingest_uploads",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("job_id", sa.Text(), nullable=False),
        sa.Column("content", postgresql.BYTEA(), nullable=False),
        sa.Column("content_type", sa.Text(), nullable=True),
        sa.Column("content_sha256", sa.Text(), nullable=False),
        sa.Column("submitter_clearance", sa.Text(), nullable=False),
        sa.Column("submitter_roles", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("recovery_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("tenant_id", "job_id", name=op.f("ingest_uploads_pkey")),
        sa.ForeignKeyConstraint(
            ["tenant_id", "job_id"],
            ["rag.ingest_jobs.tenant_id", "rag.ingest_jobs.job_id"],
            name=op.f("ingest_uploads_job_fkey"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "content_sha256 ~ '^[0-9a-f]{64}$'", name=op.f("ingest_uploads_sha256_check")
        ),
        sa.CheckConstraint(
            f"submitter_clearance IN {CLASSIFICATIONS}",
            name=op.f("ingest_uploads_clearance_check"),
        ),
        sa.CheckConstraint("recovery_count >= 0", name=op.f("ingest_uploads_recovery_count_check")),
        schema="rag",
    )

    op.execute("ALTER TABLE rag.ingest_uploads ENABLE ROW LEVEL SECURITY")
    op.execute(f"CREATE POLICY tenant_isolation ON rag.ingest_uploads {POLICY}")

    op.execute("GRANT SELECT, INSERT, DELETE ON rag.ingest_uploads TO rag_runtime")

    op.execute("DROP FUNCTION rag.fail_stale_ingest_jobs(double precision)")
    op.execute(SWEEP_FUNCTION)
    op.execute("REVOKE ALL ON FUNCTION rag.fail_stale_ingest_jobs(double precision) FROM PUBLIC")
    op.execute(
        "GRANT EXECUTE ON FUNCTION rag.fail_stale_ingest_jobs(double precision) TO rag_runtime"
    )

    op.execute(CLAIM_FUNCTION)
    op.execute(
        "REVOKE ALL ON FUNCTION rag.claim_stale_ingest_jobs("
        "double precision, integer, integer) FROM PUBLIC"
    )
    op.execute(
        "GRANT EXECUTE ON FUNCTION rag.claim_stale_ingest_jobs("
        "double precision, integer, integer) TO rag_runtime"
    )


def downgrade() -> None:
    raise NotImplementedError("forward-only: write a new revision or restore a backup")
