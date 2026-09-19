"""store document media type for ingestion validation"""
from alembic import op
import sqlalchemy as sa

revision = "0003_document_media_type"
down_revision = "0002_agent_run_idempotency"
branch_labels = None
depends_on = None


def upgrade():
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("documents")}
    if "media_type" not in columns:
        op.add_column("documents", sa.Column("media_type", sa.String(120), nullable=False, server_default="text/plain"))


def downgrade():
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("documents")}
    if "media_type" in columns:
        op.drop_column("documents", "media_type")
