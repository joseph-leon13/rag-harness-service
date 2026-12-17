"""0005_document_attributes: the attributes a visibility policy reads, stored on the document.

Revisions are frozen once released. Imports only alembic and sqlalchemy.

Adds `department`, `region` and `tags` to `rag.documents`, and the same three to `rag.ingest_jobs`
and `rag.ingest_uploads` (the attributes the document will carry once a resumed job indexes it).
Attributes live on the document row only, never on chunks or postings, so a change to them applies
to search immediately, exactly like classification.

The visibility predicate must be a real boolean for every row, so the columns are closed against
NULL where the predicate cannot guard it: `tags` is NOT NULL with a NULL-free array (a NULL array
would make `NOT (tags && x)` NULL and silently drop the row), and department/region may be NULL
(the predicate guards them with IS NULL OR). Each CHECK mirrors the application's attribute-value
rule (`^[a-z0-9][a-z0-9._-]{0,63}$`, at most 32 tags), so a stored value can never make the
application's own validation raise at read time. A per-element regex cannot be written as a
CHECK over an array directly (a CHECK cannot hold a subquery); the joined-string form below is
equivalent: no element is empty or holds a space (so the space-joined string splits back into
exactly the elements), and every piece then has to match the value rule.

No new table, policy or grant: `rag_runtime` already holds table-level grants and the
`tenant_isolation` policy covers every column of the row. Existing rows become unscoped (NULL,
NULL, empty), which the default policy shows to everyone who passes the clearance rule.

Locking: each ADD COLUMN with a constant default is metadata-only, but each ADD CONSTRAINT takes an
ACCESS EXCLUSIVE lock and scans its table once to validate; cheap at this service's table sizes,
and the upgrade runs before the application starts. Deploy the application with this revision: an
older application replacing a document would not rewrite its attributes.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

TABLES = ("documents", "ingest_jobs", "ingest_uploads")

VALUE = "[a-z0-9][a-z0-9._-]{0,63}"


def scalar_check(column: str) -> str:
    return f"{column} IS NULL OR {column} ~ '^{VALUE}$'"


def tags_check() -> str:
    return (
        "cardinality(tags) <= 32 AND array_position(tags, NULL) IS NULL "
        "AND array_position(tags, '') IS NULL AND strpos(array_to_string(tags, ''), ' ') = 0 "
        f"AND (cardinality(tags) = 0 OR array_to_string(tags, ' ') ~ '^{VALUE}( {VALUE})*$')"
    )


def upgrade() -> None:
    for table in TABLES:
        op.add_column(table, sa.Column("department", sa.Text(), nullable=True), schema="rag")
        op.add_column(table, sa.Column("region", sa.Text(), nullable=True), schema="rag")
        op.add_column(
            table,
            sa.Column(
                "tags",
                postgresql.ARRAY(sa.Text()),
                nullable=False,
                server_default=sa.text("'{}'::text[]"),
            ),
            schema="rag",
        )
        for column in ("department", "region"):
            op.create_check_constraint(
                op.f(f"{table}_{column}_check"), table, scalar_check(column), schema="rag"
            )
        op.create_check_constraint(op.f(f"{table}_tags_check"), table, tags_check(), schema="rag")


def downgrade() -> None:
    raise NotImplementedError("forward-only: write a new revision or restore a backup")
