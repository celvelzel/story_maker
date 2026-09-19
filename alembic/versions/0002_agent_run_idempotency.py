"""add durable turn idempotency key"""
from alembic import op
import sqlalchemy as sa

revision = "0002_agent_run_idempotency"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    columns = {column["name"] for column in sa.inspect(bind).get_columns("agent_runs")}
    if "idempotency_key" not in columns:
        op.add_column("agent_runs", sa.Column("idempotency_key", sa.String(200), nullable=True))
    indexes = {index["name"] for index in sa.inspect(bind).get_indexes("agent_runs")}
    if "uq_agent_run_idempotency_key" not in indexes:
        op.create_index("uq_agent_run_idempotency_key", "agent_runs", ["session_id", "idempotency_key"], unique=True)


def downgrade():
    bind = op.get_bind()
    indexes = {index["name"] for index in sa.inspect(bind).get_indexes("agent_runs")}
    if "uq_agent_run_idempotency_key" in indexes:
        op.drop_index("uq_agent_run_idempotency_key", table_name="agent_runs")
    columns = {column["name"] for column in sa.inspect(bind).get_columns("agent_runs")}
    if "idempotency_key" in columns:
        op.drop_column("agent_runs", "idempotency_key")
