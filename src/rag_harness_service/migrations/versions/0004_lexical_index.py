"""0004_lexical_index: lexical postings, identifier postings and parent blocks for hybrid retrieval.

FROZEN. Never edit once merged: add a new revision. Imports only alembic and sqlalchemy.

Adds the analyzer and chunker stamps on documents, the per-chunk analyzer stamp, term count and
parent block reference, three tenant tables (`chunk_parents`, `chunk_terms`, `chunk_identifiers`)
under the same RLS policy and grants as every tenant table, and the retrieval configuration hash
and diagnostics on traces. Every new index is a btree: lookups are exact and ranking happens in
SQL after the visibility filter (an access-method gate enforces that nothing approximate is added).
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

NEW_TENANT_TABLES = ("chunk_parents", "chunk_terms", "chunk_identifiers")

POLICY = (
    "USING (tenant_id = current_setting('app.tenant_id', true)) "
    "WITH CHECK (tenant_id = current_setting('app.tenant_id', true))"
)


def upgrade() -> None:
    op.add_column(
        "documents", sa.Column("analyzer_version", sa.Text(), nullable=True), schema="rag"
    )
    op.add_column("documents", sa.Column("chunker_version", sa.Text(), nullable=True), schema="rag")

    # Parents first: chunks reference them. A parent is unique within its document.
    op.create_table(
        "chunk_parents",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("parent_id", sa.Text(collation="C"), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint(
            "tenant_id", "doc_id", "parent_id", name=op.f("chunk_parents_pkey")
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "doc_id"],
            ["rag.documents.tenant_id", "rag.documents.doc_id"],
            name=op.f("chunk_parents_tenant_id_doc_id_fkey"),
            ondelete="CASCADE",
        ),
        schema="rag",
    )

    op.add_column("chunks", sa.Column("analyzer_version", sa.Text(), nullable=True), schema="rag")
    op.add_column("chunks", sa.Column("term_count", sa.Integer(), nullable=True), schema="rag")
    op.add_column(
        "chunks", sa.Column("parent_id", sa.Text(collation="C"), nullable=True), schema="rag"
    )
    op.create_check_constraint(
        op.f("chunks_term_count_check"), "chunks", "term_count >= 0", schema="rag"
    )
    # Stamped chunks and counted chunks are the same set: neither column can exist alone.
    op.create_check_constraint(
        op.f("chunks_lexical_stamp"),
        "chunks",
        "(analyzer_version IS NULL) = (term_count IS NULL)",
        schema="rag",
    )
    # A NULL parent_id is not checked (MATCH SIMPLE): only chunks that name a parent are bound.
    op.create_foreign_key(
        op.f("chunks_parent_fk"),
        "chunks",
        "chunk_parents",
        ["tenant_id", "doc_id", "parent_id"],
        ["tenant_id", "doc_id", "parent_id"],
        source_schema="rag",
        referent_schema="rag",
        ondelete="CASCADE",
    )

    op.create_table(
        "chunk_terms",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("chunk_id", sa.Text(collation="C"), nullable=False),
        sa.Column("term", sa.Text(collation="C"), nullable=False),
        sa.Column("tf", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint(
            "tenant_id", "doc_id", "chunk_id", "term", name=op.f("chunk_terms_pkey")
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "doc_id", "chunk_id"],
            ["rag.chunks.tenant_id", "rag.chunks.doc_id", "rag.chunks.chunk_id"],
            name=op.f("chunk_terms_chunk_fkey"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("tf >= 1", name=op.f("chunk_terms_tf_check")),
        schema="rag",
    )
    op.create_index("chunk_terms_term_idx", "chunk_terms", ["tenant_id", "term"], schema="rag")

    op.create_table(
        "chunk_identifiers",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("chunk_id", sa.Text(collation="C"), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("value", sa.Text(collation="C"), nullable=False),
        sa.Column("count", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint(
            "tenant_id", "doc_id", "chunk_id", "kind", "value", name=op.f("chunk_identifiers_pkey")
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "doc_id", "chunk_id"],
            ["rag.chunks.tenant_id", "rag.chunks.doc_id", "rag.chunks.chunk_id"],
            name=op.f("chunk_identifiers_chunk_fkey"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("count >= 1", name=op.f("chunk_identifiers_count_check")),
        schema="rag",
    )
    op.create_index(
        "chunk_identifiers_value_idx", "chunk_identifiers", ["tenant_id", "value"], schema="rag"
    )

    op.add_column(
        "traces", sa.Column("retrieval_config_hash", sa.Text(), nullable=True), schema="rag"
    )
    op.add_column(
        "traces",
        sa.Column("retrieval_diagnostics", postgresql.JSONB(), nullable=True),
        schema="rag",
    )

    for table in NEW_TENANT_TABLES:
        op.execute(f"ALTER TABLE rag.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY tenant_isolation ON rag.{table} {POLICY}")

    # Rows are replaced wholesale with their chunks (delete + insert), never updated in place.
    op.execute(
        "GRANT SELECT, INSERT, DELETE ON rag.chunk_parents, rag.chunk_terms, "
        "rag.chunk_identifiers TO rag_runtime"
    )


def downgrade() -> None:
    raise NotImplementedError("forward-only: write a new revision or restore a backup")
