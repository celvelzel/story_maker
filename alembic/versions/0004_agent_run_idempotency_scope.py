"""scope the turn idempotency key to one session"""
from alembic import op
import sqlalchemy as sa
import warnings

revision = "0004_agent_run_idempotency_scope"
down_revision = "0003_document_media_type"
branch_labels = None
depends_on = None

CONSTRAINT_NAME = "agent_runs_idempotency_key"


def _stray_unique_constraint(bind):
    """Return the name of a unique constraint on the idempotency key alone."""
    for constraint in sa.inspect(bind).get_unique_constraints("agent_runs"):
        if list(constraint["column_names"] or ()) == ["idempotency_key"]:
            return constraint["name"]
    return None


def upgrade():
    """Drop the global unique constraint left by the ORM of an earlier schema.

    A turn idempotency key identifies a turn inside one session.  The
    composite constraint on (session_id, idempotency_key) already protects
    that contract, so the global constraint only made the database refuse
    the same key in a second session.
    """
    bind = op.get_bind()
    name = _stray_unique_constraint(bind)
    if not name:
        return
    if bind.dialect.name != "postgresql":
        warnings.warn(
            "SQLite cannot drop a unique constraint without rebuilding the "
            "table. The stricter constraint only refuses reusing one "
            "idempotency key in a second session, so the database stays "
            "usable; recreate it to reach the canonical shape.",
            stacklevel=2,
        )
        return
    op.drop_constraint(name, "agent_runs", type_="unique")


def downgrade():
    """Restore the global unique constraint."""
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        warnings.warn(
            "SQLite cannot restore a unique constraint without rebuilding "
            "the table; recreate the database to return to the previous shape.",
            stacklevel=2,
        )
        return
    if _stray_unique_constraint(bind):
        return
    op.create_unique_constraint(CONSTRAINT_NAME, "agent_runs", ["idempotency_key"])
