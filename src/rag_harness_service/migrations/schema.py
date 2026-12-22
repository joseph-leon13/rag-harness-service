"""The declared schema of the `rag` tables: what the revisions must add up to.

Revisions are frozen history; this module is the CURRENT declaration, edited together with every
new revision. Three gates keep the two equal (tests/pg/test_pg_schema_drift.py): `alembic check`
(tables, columns, indexes, foreign keys, types, defaults), a structural catalog diff of
`metadata.create_all` against the migrated database (CHECK expressions, primary keys,
collations, identity), and an RLS gate derived from `TENANT_COLUMN` below.

Only tables and constraints are declared. Row-level security, policies, grants, the SECURITY
DEFINER sweep function and the LangGraph tables are not metadata: they live in the revisions
(and the catalog golden) and are guarded there.

Every constraint and index has an explicit name and the metadata has no naming convention, so no
name depends on PostgreSQL's naming algorithm or on a convention nobody wrote down. Nothing in
the application imports this module (the import contracts in pyproject.toml enforce that).
"""

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

SCHEMA = "rag"
TENANT_COLUMN = "tenant_id"  # a table with this column is tenant data: it needs RLS
CLASSIFICATIONS = "('public','internal','confidential','restricted')"

metadata = sa.MetaData(schema=SCHEMA)


def _timestamp(name: str, *, nullable: bool = False, server_default=None) -> sa.Column:
    return sa.Column(
        name, sa.DateTime(timezone=True), nullable=nullable, server_default=server_default
    )


# Document attributes (revision 0005): the same value rule as the application's attribute check.
ATTRIBUTE_VALUE = "[a-z0-9][a-z0-9._-]{0,63}"


def _attribute_columns() -> list[sa.Column]:
    return [
        sa.Column("department", sa.Text(), nullable=True),
        sa.Column("region", sa.Text(), nullable=True),
        sa.Column(
            "tags",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        ),
    ]


def _attribute_checks(table: str) -> list[sa.CheckConstraint]:
    scalars = [
        sa.CheckConstraint(
            f"{column} IS NULL OR {column} ~ '^{ATTRIBUTE_VALUE}$'",
            name=f"{table}_{column}_check",
        )
        for column in ("department", "region")
    ]
    tags = sa.CheckConstraint(
        "cardinality(tags) <= 32 AND array_position(tags, NULL) IS NULL "
        "AND array_position(tags, '') IS NULL AND strpos(array_to_string(tags, ''), ' ') = 0 "
        f"AND (cardinality(tags) = 0 OR array_to_string(tags, ' ') "
        f"~ '^{ATTRIBUTE_VALUE}( {ATTRIBUTE_VALUE})*$')",
        name=f"{table}_tags_check",
    )
    return [*scalars, tags]


documents = sa.Table(
    "documents",
    metadata,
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
    sa.Column("analyzer_version", sa.Text(), nullable=True),
    sa.Column("chunker_version", sa.Text(), nullable=True),
    *_attribute_columns(),
    sa.PrimaryKeyConstraint("tenant_id", "doc_id", name="documents_pkey"),
    sa.CheckConstraint(
        f"classification IN {CLASSIFICATIONS}", name="documents_classification_check"
    ),
    sa.CheckConstraint("embedding_model <> ''", name="documents_embedding_model_check"),
    sa.CheckConstraint("embedding_dim BETWEEN 1 AND 16000", name="documents_embedding_dim_check"),
    sa.CheckConstraint("chunk_count >= 1", name="documents_chunk_count_check"),
    *_attribute_checks("documents"),
)

chunk_parents = sa.Table(
    "chunk_parents",
    metadata,
    sa.Column("tenant_id", sa.Text(), nullable=False),
    sa.Column("doc_id", sa.Text(), nullable=False),
    sa.Column("parent_id", sa.Text(collation="C"), nullable=False),
    sa.Column("text", sa.Text(), nullable=False),
    sa.PrimaryKeyConstraint("tenant_id", "doc_id", "parent_id", name="chunk_parents_pkey"),
    sa.ForeignKeyConstraint(
        ["tenant_id", "doc_id"],
        ["rag.documents.tenant_id", "rag.documents.doc_id"],
        name="chunk_parents_tenant_id_doc_id_fkey",
        ondelete="CASCADE",
    ),
)

chunks = sa.Table(
    "chunks",
    metadata,
    sa.Column("tenant_id", sa.Text(), nullable=False),
    sa.Column("doc_id", sa.Text(), nullable=False),
    sa.Column("chunk_id", sa.Text(collation="C"), nullable=False),  # == Python str order
    sa.Column("text", sa.Text(), nullable=False),
    sa.Column("embedding", Vector(), nullable=False),  # untyped: the dimension is per row
    sa.Column("embedding_model", sa.Text(), nullable=False),
    sa.Column("embedding_dim", sa.Integer(), nullable=False),
    sa.Column(
        "metadata",
        postgresql.JSONB(),
        nullable=False,
        server_default=sa.text("'{}'::jsonb"),
    ),
    sa.Column("analyzer_version", sa.Text(), nullable=True),
    sa.Column("term_count", sa.Integer(), nullable=True),
    sa.Column("parent_id", sa.Text(collation="C"), nullable=True),
    sa.PrimaryKeyConstraint("tenant_id", "doc_id", "chunk_id", name="chunks_pkey"),
    sa.ForeignKeyConstraint(
        ["tenant_id", "doc_id"],
        ["rag.documents.tenant_id", "rag.documents.doc_id"],
        name="chunks_tenant_id_doc_id_fkey",
        ondelete="CASCADE",
    ),
    sa.ForeignKeyConstraint(
        ["tenant_id", "doc_id", "parent_id"],
        ["rag.chunk_parents.tenant_id", "rag.chunk_parents.doc_id", "rag.chunk_parents.parent_id"],
        name="chunks_parent_fk",
        ondelete="CASCADE",
    ),
    sa.CheckConstraint("vector_dims(embedding) = embedding_dim", name="chunks_check"),
    sa.CheckConstraint("term_count >= 0", name="chunks_term_count_check"),
    sa.CheckConstraint(
        "(analyzer_version IS NULL) = (term_count IS NULL)", name="chunks_lexical_stamp"
    ),
    # Every index is a btree: search is exact (filter-before-rank). An access-method gate enforces
    # this (no hnsw, ivfflat or approximate full-text index).
    sa.Index("chunks_search_idx", "tenant_id", "embedding_model", "embedding_dim"),
)

chunk_terms = sa.Table(
    "chunk_terms",
    metadata,
    sa.Column("tenant_id", sa.Text(), nullable=False),
    sa.Column("doc_id", sa.Text(), nullable=False),
    sa.Column("chunk_id", sa.Text(collation="C"), nullable=False),
    sa.Column("term", sa.Text(collation="C"), nullable=False),
    sa.Column("tf", sa.Integer(), nullable=False),
    sa.PrimaryKeyConstraint("tenant_id", "doc_id", "chunk_id", "term", name="chunk_terms_pkey"),
    sa.ForeignKeyConstraint(
        ["tenant_id", "doc_id", "chunk_id"],
        ["rag.chunks.tenant_id", "rag.chunks.doc_id", "rag.chunks.chunk_id"],
        name="chunk_terms_chunk_fkey",
        ondelete="CASCADE",
    ),
    sa.CheckConstraint("tf >= 1", name="chunk_terms_tf_check"),
    sa.Index("chunk_terms_term_idx", "tenant_id", "term"),
)

chunk_identifiers = sa.Table(
    "chunk_identifiers",
    metadata,
    sa.Column("tenant_id", sa.Text(), nullable=False),
    sa.Column("doc_id", sa.Text(), nullable=False),
    sa.Column("chunk_id", sa.Text(collation="C"), nullable=False),
    sa.Column("kind", sa.Text(), nullable=False),
    sa.Column("value", sa.Text(collation="C"), nullable=False),
    sa.Column("count", sa.Integer(), nullable=False),
    sa.PrimaryKeyConstraint(
        "tenant_id", "doc_id", "chunk_id", "kind", "value", name="chunk_identifiers_pkey"
    ),
    sa.ForeignKeyConstraint(
        ["tenant_id", "doc_id", "chunk_id"],
        ["rag.chunks.tenant_id", "rag.chunks.doc_id", "rag.chunks.chunk_id"],
        name="chunk_identifiers_chunk_fkey",
        ondelete="CASCADE",
    ),
    sa.CheckConstraint("count >= 1", name="chunk_identifiers_count_check"),
    sa.Index("chunk_identifiers_value_idx", "tenant_id", "value"),
)

ingest_jobs = sa.Table(
    "ingest_jobs",
    metadata,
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
    *_attribute_columns(),
    sa.PrimaryKeyConstraint("tenant_id", "job_id", name="ingest_jobs_pkey"),
    sa.CheckConstraint(
        f"classification IN {CLASSIFICATIONS}", name="ingest_jobs_classification_check"
    ),
    sa.CheckConstraint(
        "status IN ('queued','running','failed','completed')", name="ingest_jobs_status_check"
    ),
    *_attribute_checks("ingest_jobs"),
    sa.Index(
        "ingest_jobs_active_idx",
        "tenant_id",
        postgresql_where=sa.text("status IN ('queued','running')"),
    ),
    sa.Index(
        "ingest_jobs_lease_idx",
        "lease_at",
        postgresql_where=sa.text("status IN ('queued','running')"),
    ),
)

ingest_uploads = sa.Table(
    "ingest_uploads",
    metadata,
    sa.Column("tenant_id", sa.Text(), nullable=False),
    sa.Column("job_id", sa.Text(), nullable=False),
    sa.Column("content", postgresql.BYTEA(), nullable=False),
    sa.Column("content_type", sa.Text(), nullable=True),
    sa.Column("content_sha256", sa.Text(), nullable=False),
    sa.Column("submitter_clearance", sa.Text(), nullable=False),
    sa.Column("submitter_roles", postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column("recovery_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
    sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")
    ),
    *_attribute_columns(),
    *(
        sa.Column(
            name,
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        )
        for name in ("submitter_departments", "submitter_regions", "submitter_tags")
    ),
    sa.Column("authority_expires_at", sa.DateTime(timezone=True), nullable=True),
    sa.PrimaryKeyConstraint("tenant_id", "job_id", name="ingest_uploads_pkey"),
    sa.ForeignKeyConstraint(
        ["tenant_id", "job_id"],
        ["rag.ingest_jobs.tenant_id", "rag.ingest_jobs.job_id"],
        name="ingest_uploads_job_fkey",
        ondelete="CASCADE",
    ),
    sa.CheckConstraint("content_sha256 ~ '^[0-9a-f]{64}$'", name="ingest_uploads_sha256_check"),
    sa.CheckConstraint(
        f"submitter_clearance IN {CLASSIFICATIONS}", name="ingest_uploads_clearance_check"
    ),
    sa.CheckConstraint("recovery_count >= 0", name="ingest_uploads_recovery_count_check"),
    *_attribute_checks("ingest_uploads"),
)

traces = sa.Table(
    "traces",
    metadata,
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
    sa.Column("retrieval_config_hash", sa.Text(), nullable=True),
    sa.Column("retrieval_diagnostics", postgresql.JSONB(), nullable=True),
    sa.Column(
        "source_doc_ids",
        postgresql.ARRAY(sa.Text()),
        nullable=False,
        server_default=sa.text("'{}'::text[]"),
    ),
    sa.PrimaryKeyConstraint("tenant_id", "trace_id", name="traces_pkey"),
    sa.CheckConstraint("origin IN ('api','eval')", name="traces_origin_check"),
    sa.CheckConstraint(
        f"max_classification IN {CLASSIFICATIONS}", name="traces_max_classification_check"
    ),
    sa.Index("traces_thread_idx", "tenant_id", "thread_id", "created_at", "trace_id"),
)

feedback = sa.Table(
    "feedback",
    metadata,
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
    sa.PrimaryKeyConstraint("tenant_id", "feedback_id", name="feedback_pkey"),
    sa.CheckConstraint("rating IN ('up','down')", name="feedback_rating_check"),
    sa.CheckConstraint(
        "candidate_state IN ('pending_review','approved','rejected')",
        name="feedback_candidate_state_check",
    ),
    sa.Index("feedback_state_idx", "tenant_id", "candidate_state", "seq"),
)

eval_examples = sa.Table(
    "eval_examples",
    metadata,
    sa.Column("seq", sa.BigInteger(), sa.Identity(always=True), nullable=False),
    sa.Column("tenant_id", sa.Text(), nullable=False),
    sa.Column("example_id", sa.Text(), nullable=False),
    sa.Column("question", sa.Text(), nullable=False),
    sa.Column("relevant_doc_ids", postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column("reference_answer", sa.Text(), nullable=True),
    sa.Column("source_feedback_id", sa.Text(), nullable=True),
    _timestamp("created_at", server_default=sa.text("now()")),
    sa.PrimaryKeyConstraint("tenant_id", "example_id", name="eval_examples_pkey"),
    sa.Index(
        "eval_examples_source_uq",
        "tenant_id",
        "source_feedback_id",
        unique=True,
        postgresql_where=sa.text("source_feedback_id IS NOT NULL"),
    ),
)

episodes = sa.Table(
    "episodes",
    metadata,
    sa.Column("seq", sa.BigInteger(), sa.Identity(always=True), nullable=False),
    sa.Column("tenant_id", sa.Text(), nullable=False),
    sa.Column("user_id", sa.Text(), nullable=False),
    sa.Column("thread_id", sa.Text(), nullable=False),
    sa.Column("trace_id", sa.Text(), nullable=False),
    sa.Column("question", sa.Text(), nullable=False),
    sa.Column("answer", sa.Text(), nullable=False),
    _timestamp("created_at"),
    sa.PrimaryKeyConstraint("tenant_id", "user_id", "trace_id", name="episodes_pkey"),
)
sa.Index("episodes_recent_idx", episodes.c.tenant_id, episodes.c.user_id, episodes.c.seq.desc())

# Global, not tenant data: no RLS (the RLS gates allowlist it).
feature_flags = sa.Table(
    "feature_flags",
    metadata,
    sa.Column("name", sa.Text(), nullable=False),
    sa.Column("enabled", sa.Boolean(), nullable=False),
    sa.Column("updated_by", sa.Text(), nullable=True),
    _timestamp("updated_at", server_default=sa.text("now()")),
    sa.PrimaryKeyConstraint("name", name="feature_flags_pkey"),
)
