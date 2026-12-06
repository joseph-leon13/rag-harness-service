"""${message}

FROZEN once merged: never edit a merged revision, add a new one. Imports only alembic and
sqlalchemy (never the application). Forward-only: downgrade() raises.
"""

import sqlalchemy as sa
from alembic import op
${imports if imports else ""}

revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}
branch_labels = None
depends_on = None


def upgrade() -> None:
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    raise NotImplementedError("forward-only: write a new revision or restore a backup")
