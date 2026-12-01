"""persist parsed code structure for repository files

Revision ID: 20240104_code_structure
Revises: 20240103_rls_policies
Create Date: 2024-01-04 00:00:00.000000
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20240104_code_structure"
down_revision = "20240103_rls_policies"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "repository_files",
        sa.Column(
            "structure",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )


def downgrade() -> None:
    op.drop_column("repository_files", "structure")
