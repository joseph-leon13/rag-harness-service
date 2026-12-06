"""0001_init: the Phase 2 schema, reproduced from the former numbered-SQL migration 0001.

FROZEN. Never edit once merged: add a new revision. Imports only alembic and sqlalchemy.

Every constraint and index carries the explicit final name PostgreSQL gave it in the old SQL, so
nothing depends on PostgreSQL's naming algorithm and nothing is renamed. Row-level security is
ENABLE only, never FORCE: the owner role bypasses it, which is what lets the SECURITY DEFINER
sweep function work. The old SQL also granted SELECT on its own migration ledger; that table does
not exist here, and the version table's grant is the migrator's job.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TENANT_TABLES = (
    "documents",
    "chunks",
    "ingest_jobs",
    "traces",
    "feedback",
    "eval_examples",
    "episodes",
)
POLICY = (
    "USING (tenant_id = current_setting('app.tenant_id', true)) "
    "WITH CHECK (tenant_id = current_setting('app.tenant_id', true))"
)
CLASSIFICATIONS = "('public','internal','confidential','restricted')"

PREFLIGHT = """
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
    RAISE EXCEPTION 'extension "vector" missing: a superuser must CREATE EXTENSION vector here';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_runtime') THEN
    RAISE EXCEPTION 'role "rag_runtime" missing: create it in the database bootstrap';
  END IF;
END $$
"""

# SQL at column 0 on purpose: the text between the dollar quotes is stored verbatim as prosrc.
SWEEP_FUNCTION = """
CREATE FUNCTION rag.fail_stale_ingest_jobs(p_lease_seconds double precision, p_error text)
RETURNS integer LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE n integer;
BEGIN
  UPDATE rag.ingest_jobs
     SET status = 'failed', error = p_error, updated_at = now(), lease_at = now()
   WHERE status IN ('queued','running')
     AND lease_at <= now() - make_interval(secs => p_lease_seconds);
  GET DIAGNOSTICS n = ROW_COUNT;
  RETURN n;
END $$
"""


class Vector(sa.types.UserDefinedType):
    """Local copy of the pgvector column type (untyped: the dimension is per row), so this
    revision stays frozen against a dependency upgrade."""

    cache_ok = True

    def get_col_spec(self, **kw):
        return "vector"


def _timestamp(name: str, *, nullable: bool = False, server_default=None) -> sa.Column:
    return sa.Column(
        name, sa.DateTime(timezone=True), nullable=nullable, server_default=server_default
    )


def upgrade() -> None:
    op.execute(PREFLIGHT)
    op.execute("CREATE SCHEMA IF NOT EXISTS langgraph")
    op.execute("GRANT USAGE ON SCHEMA rag, langgraph TO rag_runtime")

    op.create_table(
        "documents",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("owner_user_id", sa.Text(), nullable=False),
        sa.Column("classification", sa.Text(), nullable=False),
        sa.Column("source_name", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("embedding_dim", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        _timestamp("created_at"),
        _timestamp("updated_at"),
        sa.PrimaryKeyConstraint("tenant_id", "doc_id", name=op.f("documents_pkey")),
        sa.CheckConstraint(
            f"classification IN {CLASSIFICATIONS}", name=op.f("documents_classification_check")
        ),
        sa.CheckConstraint("embedding_model <> ''", name=op.f("documents_embedding_model_check")),
        sa.CheckConstraint(
            "embedding_dim BETWEEN 1 AND 16000", name=op.f("documents_embedding_dim_check")
        ),
        sa.CheckConstraint("chunk_count >= 1", name=op.f("documents_chunk_count_check")),
        schema="rag",
    )

    # Untyped vector: the dimension is per row (enforced by the CHECK). Classification lives ONLY on
    # documents; embedding model/dim are immutable per document version, so copying them is safe.
    op.create_table(
        "chunks",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("chunk_id", sa.Text(collation="C"), nullable=False),  # == Python str order
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("embedding_dim", sa.Integer(), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.PrimaryKeyConstraint("tenant_id", "doc_id", "chunk_id", name=op.f("chunks_pkey")),
        sa.ForeignKeyConstraint(
            ["tenant_id", "doc_id"],
            ["rag.documents.tenant_id", "rag.documents.doc_id"],
            name=op.f("chunks_tenant_id_doc_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("vector_dims(embedding) = embedding_dim", name=op.f("chunks_check")),
        schema="rag",
    )
    # NO hnsw/ivfflat index: search is exact (filter-before-rank). A gate test enforces this.
    op.create_index(
        "chunks_search_idx",
        "chunks",
        ["tenant_id", "embedding_model", "embedding_dim"],
        schema="rag",
    )

    op.create_table(
        "ingest_jobs",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("job_id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("source_name", sa.Text(), nullable=False),
        sa.Column("classification", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=True),
        _timestamp("created_at"),
        _timestamp("updated_at"),
        _timestamp("lease_at", server_default=sa.text("now()")),  # DB clock only
        sa.PrimaryKeyConstraint("tenant_id", "job_id", name=op.f("ingest_jobs_pkey")),
        sa.CheckConstraint(
            f"classification IN {CLASSIFICATIONS}", name=op.f("ingest_jobs_classification_check")
        ),
        sa.CheckConstraint(
            "status IN ('queued','running','failed','completed')",
            name=op.f("ingest_jobs_status_check"),
        ),
        schema="rag",
    )
    op.create_index(
        "ingest_jobs_active_idx",
        "ingest_jobs",
        ["tenant_id"],
        schema="rag",
        postgresql_where=sa.text("status IN ('queued','running')"),
    )
    op.create_index(
        "ingest_jobs_lease_idx",
        "ingest_jobs",
        ["lease_at"],
        schema="rag",
        postgresql_where=sa.text("status IN ('queued','running')"),
    )

    op.create_table(
        "traces",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("trace_id", sa.Text(collation="C"), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("effective_question", sa.Text(), nullable=False),
        sa.Column("retrieved_doc_ids", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("retrieved_chunk_ids", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("model_alias", sa.Text(), nullable=False),
        sa.Column("model_id", sa.Text(), nullable=True),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column("skill_name", sa.Text(), nullable=True),
        sa.Column("skill_version", sa.Text(), nullable=True),
        sa.Column("execution_modes", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("citations_verified", sa.Boolean(), nullable=False),
        sa.Column("unknown_citations", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("origin", sa.Text(), nullable=False),
        sa.Column("max_classification", sa.Text(), nullable=True),
        _timestamp("created_at"),
        sa.PrimaryKeyConstraint("tenant_id", "trace_id", name=op.f("traces_pkey")),
        sa.CheckConstraint("origin IN ('api','eval')", name=op.f("traces_origin_check")),
        sa.CheckConstraint(
            f"max_classification IN {CLASSIFICATIONS}",
            name=op.f("traces_max_classification_check"),
        ),
        schema="rag",
    )
    op.create_index(
        "traces_thread_idx",
        "traces",
        ["tenant_id", "thread_id", "created_at", "trace_id"],
        schema="rag",
    )

    op.create_table(
        "feedback",
        sa.Column("seq", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("feedback_id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("trace_id", sa.Text(), nullable=False),
        sa.Column("rating", sa.Text(), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("corrected_answer", sa.Text(), nullable=True),
        sa.Column("candidate_state", sa.Text(), nullable=True),
        sa.Column("reviewed_by", sa.Text(), nullable=True),
        _timestamp("reviewed_at", nullable=True),
        _timestamp("created_at"),
        sa.PrimaryKeyConstraint("tenant_id", "feedback_id", name=op.f("feedback_pkey")),
        sa.CheckConstraint("rating IN ('up','down')", name=op.f("feedback_rating_check")),
        sa.CheckConstraint(
            "candidate_state IN ('pending_review','approved','rejected')",
            name=op.f("feedback_candidate_state_check"),
        ),
        schema="rag",
    )
    op.create_index(
        "feedback_state_idx",
        "feedback",
        ["tenant_id", "candidate_state", "seq"],
        schema="rag",
    )

    op.create_table(
        "eval_examples",
        sa.Column("seq", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("example_id", sa.Text(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("relevant_doc_ids", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("reference_answer", sa.Text(), nullable=True),
        sa.Column("source_feedback_id", sa.Text(), nullable=True),
        _timestamp("created_at", server_default=sa.text("now()")),
        sa.PrimaryKeyConstraint("tenant_id", "example_id", name=op.f("eval_examples_pkey")),
        schema="rag",
    )
    op.create_index(
        "eval_examples_source_uq",
        "eval_examples",
        ["tenant_id", "source_feedback_id"],
        unique=True,
        schema="rag",
        postgresql_where=sa.text("source_feedback_id IS NOT NULL"),
    )

    op.create_table(
        "episodes",
        sa.Column("seq", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("trace_id", sa.Text(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        _timestamp("created_at"),
        sa.PrimaryKeyConstraint("tenant_id", "user_id", "trace_id", name=op.f("episodes_pkey")),
        schema="rag",
    )
    op.create_index(
        "episodes_recent_idx",
        "episodes",
        ["tenant_id", "user_id", sa.text("seq DESC")],
        schema="rag",
    )

    # Global, not tenant data: no RLS (allowlisted in the RLS gate test).
    op.create_table(
        "feature_flags",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("updated_by", sa.Text(), nullable=True),
        _timestamp("updated_at", server_default=sa.text("now()")),
        sa.PrimaryKeyConstraint("name", name=op.f("feature_flags_pkey")),
        schema="rag",
    )

    # Row-level security: ENABLE (not FORCE). The app role is never owner/superuser/BYPASSRLS
    # (asserted at startup); the owner role bypasses, which lets the SECURITY DEFINER sweep work.
    for table in TENANT_TABLES:
        op.execute(f"ALTER TABLE rag.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY tenant_isolation ON rag.{table} {POLICY}")

    # The ONLY cross-tenant operation: runs as the owner (bypasses RLS), callable by the runtime role.
    op.execute(SWEEP_FUNCTION)
    op.execute(
        "REVOKE ALL ON FUNCTION rag.fail_stale_ingest_jobs(double precision, text) FROM PUBLIC"
    )
    op.execute(
        "GRANT EXECUTE ON FUNCTION rag.fail_stale_ingest_jobs(double precision, text) "
        "TO rag_runtime"
    )

    # Least-privilege DML per table (traces and eval examples are append-only for the app).
    op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON rag.documents, rag.chunks TO rag_runtime")
    op.execute(
        "GRANT SELECT, INSERT, UPDATE ON rag.ingest_jobs, rag.feedback, rag.feature_flags "
        "TO rag_runtime"
    )
    op.execute("GRANT SELECT, INSERT ON rag.traces, rag.eval_examples TO rag_runtime")
    op.execute("GRANT SELECT, INSERT, DELETE ON rag.episodes TO rag_runtime")
    op.execute("GRANT USAGE ON ALL SEQUENCES IN SCHEMA rag TO rag_runtime")


def downgrade() -> None:
    raise NotImplementedError("forward-only: write a new revision or restore a backup")
