"""Remove the per-turn uniqueness constraint from tool call audits."""
from alembic import op
import sqlalchemy as sa

revision = "0005_tool_call_identity"
down_revision = "0004_agent_run_idempotency_scope"
branch_labels = None
depends_on = None

TABLE = "tool_calls"
OLD_UNIQUE = "uq_tool_call_idempotency"


def upgrade():
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns(TABLE)}
    constraints = {constraint["name"] for constraint in inspector.get_unique_constraints(TABLE)}
    with op.batch_alter_table(TABLE) as batch:
        if OLD_UNIQUE in constraints:
            batch.drop_constraint(OLD_UNIQUE, type_="unique")
        if "risk_level" not in columns:
            batch.add_column(sa.Column("risk_level", sa.String(20), nullable=False, server_default="unknown"))


def downgrade():
    # New writes leave the legacy key empty, so the old constraint normally
    # remains satisfiable. Check before SQLite has to rebuild the table.
    duplicate = op.get_bind().execute(sa.text("""
        SELECT 1 FROM tool_calls WHERE idempotency_key IS NOT NULL
        GROUP BY run_id, idempotency_key HAVING COUNT(*) > 1 LIMIT 1
    """)).first()
    if duplicate is not None:
        raise RuntimeError("Cannot restore tool_calls uniqueness: duplicate legacy turn keys exist")
    with op.batch_alter_table(TABLE) as batch:
        batch.create_unique_constraint(OLD_UNIQUE, ["run_id", "idempotency_key"])
        batch.drop_column("risk_level")
