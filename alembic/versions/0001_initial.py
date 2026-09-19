"""initial StoryWeaver persistence tables"""
from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    # The ORM metadata is the source of truth; create_all is intentionally not
    # used by the API. This migration is generated explicitly for CI and deploys.
    op.create_table("sessions", sa.Column("session_id", sa.String(80), primary_key=True), sa.Column("user_id", sa.String(160)), sa.Column("genre", sa.String(80), nullable=False), sa.Column("world_version", sa.Integer, nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    op.create_table("messages", sa.Column("message_id", sa.String(80), primary_key=True), sa.Column("session_id", sa.String(80), nullable=False), sa.Column("role", sa.String(30), nullable=False), sa.Column("content", sa.Text, nullable=False), sa.Column("run_id", sa.String(80)), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
    op.create_index("ix_messages_session_id", "messages", ["session_id"])
    op.create_table("agent_runs", sa.Column("run_id", sa.String(80), primary_key=True), sa.Column("session_id", sa.String(80), nullable=False), sa.Column("trace_id", sa.String(80), nullable=False), sa.Column("state", sa.String(40), nullable=False), sa.Column("termination_reason", sa.String(80)), sa.Column("payload", sa.JSON, nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
    op.create_index("ix_agent_runs_session_id", "agent_runs", ["session_id"])
    op.create_index("ix_agent_runs_trace_id", "agent_runs", ["trace_id"])
    op.create_table("tool_calls", sa.Column("call_id", sa.String(160), primary_key=True), sa.Column("run_id", sa.String(80), nullable=False), sa.Column("name", sa.String(120), nullable=False), sa.Column("arguments", sa.JSON, nullable=False), sa.Column("result", sa.JSON), sa.Column("idempotency_key", sa.String(200)), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.UniqueConstraint("run_id", "idempotency_key", name="uq_tool_call_idempotency"))
    op.create_index("ix_tool_calls_run_id", "tool_calls", ["run_id"])
    op.create_table("world_states", sa.Column("session_id", sa.String(80), primary_key=True), sa.Column("version", sa.Integer, nullable=False), sa.Column("snapshot", sa.JSON, nullable=False), sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    op.create_table("confirmations", sa.Column("confirmation_id", sa.String(80), primary_key=True), sa.Column("run_id", sa.String(80), nullable=False), sa.Column("session_id", sa.String(80), nullable=False), sa.Column("status", sa.String(30), nullable=False), sa.Column("proposal", sa.JSON, nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False), sa.Column("acted_at", sa.DateTime(timezone=True)))
    op.create_index("ix_confirmations_run_id", "confirmations", ["run_id"])
    op.create_index("ix_confirmations_session_id", "confirmations", ["session_id"])
    op.create_table("documents", sa.Column("version_id", sa.String(100), primary_key=True), sa.Column("world_id", sa.String(80), nullable=False), sa.Column("document_id", sa.String(80), nullable=False), sa.Column("filename", sa.String(255), nullable=False), sa.Column("status", sa.String(30), nullable=False), sa.Column("checksum", sa.String(128), nullable=False), sa.Column("config_fingerprint", sa.String(64), nullable=False), sa.Column("error", sa.Text), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
    op.create_index("ix_documents_world_id", "documents", ["world_id"])
    op.create_index("ix_documents_document_id", "documents", ["document_id"])


def downgrade():
    for table in ["documents", "confirmations", "world_states", "tool_calls", "agent_runs", "messages", "sessions"]:
        op.drop_table(table)
