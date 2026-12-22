"""0006_trace_sources: the thread's cumulative sources, stored with each answer.

Revisions are frozen once released. Imports only alembic and sqlalchemy.

Adds `rag.traces.source_doc_ids`: every document behind the thread's history at that answer. A
turn whose own trace was never saved is then still accounted for by the next one, which the review
queue reads. Existing rows become empty; their `retrieved_doc_ids` still count.

No new table, policy or grant: `rag_runtime` already holds table-level grants and the
`tenant_isolation` policy covers every column of the row. Locking: an ADD COLUMN with a constant
default is metadata-only. Deploy the application with this revision: an older application would
write the empty default.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "traces",
        sa.Column(
            "source_doc_ids",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        ),
        schema="rag",
    )


def downgrade() -> None:
    raise NotImplementedError("forward-only: write a new revision or restore a backup")
