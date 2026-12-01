"""A database built by an earlier ORM converges to the published schema."""
from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import inspect, text

REPO_ROOT = Path(__file__).resolve().parents[2]

LEGACY_CONSTRAINT = "agent_runs_idempotency_key"


def _upgrade_to_head(database_url: str) -> None:
    """Bring a stamped database to the newest revision."""
    from alembic import command
    from alembic.config import Config

    os.environ["DATABASE_URL"] = database_url
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    command.stamp(config, "0003_document_media_type")
    command.upgrade(config, "head")


def _insert_run(connection, run_id: str, session_id: str, key: str) -> None:
    connection.execute(
        text(
            "INSERT INTO agent_runs (run_id, session_id, trace_id, state, "
            "termination_reason, idempotency_key, payload, created_at) "
            "VALUES (:run_id, :session_id, 'trace-1', 'completed', NULL, :key, '{}', now())"
        ),
        {"run_id": run_id, "session_id": session_id, "key": key},
    )


def test_the_migration_drops_the_stray_global_constraint(postgres_database, postgres_url):
    """The key of one session may be used by another session afterwards."""
    with postgres_database.begin() as conn:
        conn.execute(text(f"ALTER TABLE agent_runs ADD CONSTRAINT {LEGACY_CONSTRAINT} UNIQUE (idempotency_key)"))
        _insert_run(conn, "r1", "s1", "key-1")

    _upgrade_to_head(postgres_url)

    inspector = inspect(postgres_database)
    assert inspector.get_unique_constraints("agent_runs") == []
    unique_indexes = {
        tuple(index["column_names"] or ())
        for index in inspector.get_indexes("agent_runs")
        if index.get("unique")
    }
    assert ("session_id", "idempotency_key") in unique_indexes
    with postgres_database.connect() as conn:
        assert conn.execute(text("SELECT run_id FROM agent_runs")).all() == [("r1",)]
    with postgres_database.begin() as conn:
        _insert_run(conn, "r2", "s2", "key-1")


def test_the_migration_is_a_no_op_on_a_canonical_database(postgres_database, postgres_url):
    """A database that already matches the revisions stays unchanged."""
    _upgrade_to_head(postgres_url)

    inspector = inspect(postgres_database)
    assert inspector.get_unique_constraints("agent_runs") == []
    with postgres_database.begin() as conn:
        _insert_run(conn, "r1", "s1", "key-1")
        _insert_run(conn, "r2", "s2", "key-1")
