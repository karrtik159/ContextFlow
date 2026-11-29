"""Add users.token_version for all-token revocation.

Revision ID: 4c1e7b9a2d3f
Revises: e1f2a3b4c5d6
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "4c1e7b9a2d3f"
down_revision: str | Sequence[str] | None = "e1f2a3b4c5d6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("token_version", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("users", "token_version")
