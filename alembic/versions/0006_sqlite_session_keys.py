"""Finish removing the legacy global run key on SQLite."""
from alembic import op
import sqlalchemy as sa

revision = "0006_sqlite_session_keys"
down_revision = "0005_tool_call_identity"
branch_labels = None
depends_on = None

TABLE = "agent_runs"
NAMING = {"uq": "uq_%(table_name)s_%(column_0_name)s"}


def upgrade():
    bind = op.get_bind()
    if bind.dialect.name != "sqlite":
        return
    constraints = [
        constraint["name"] or "uq_agent_runs_idempotency_key"
        for constraint in sa.inspect(bind).get_unique_constraints(TABLE)
        if constraint["column_names"] == ["idempotency_key"]
    ]
    if constraints:
        with op.batch_alter_table(TABLE, naming_convention=NAMING) as batch:
            for name in constraints:
                batch.drop_constraint(name, type_="unique")


def downgrade():
    # 0005 already specified session-scoped keys. Reintroducing a legacy
    # global constraint here could reject valid data created since upgrade.
    pass
