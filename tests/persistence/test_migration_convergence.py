"""A database built by an earlier ORM converges to the published schema."""
from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import MetaData, UniqueConstraint, inspect, text
from sqlalchemy.exc import IntegrityError

from src.persistence.db import create_database_engine
from src.persistence.models import Base

REPO_ROOT = Path(__file__).resolve().parents[2]

LEGACY_CONSTRAINT = "agent_runs_idempotency_key"


def _upgrade_to_head(database_url: str, monkeypatch, *, start: str = "0003_document_media_type") -> None:
    """Bring a stamped database to the newest revision."""
    from alembic import command
    from alembic.config import Config

    monkeypatch.setenv("DATABASE_URL", database_url)
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    command.stamp(config, start)
    command.upgrade(config, "head")


def _insert_run(connection, run_id: str, session_id: str, key: str) -> None:
    connection.execute(
        text(
            "INSERT INTO agent_runs (run_id, session_id, trace_id, state, "
            "termination_reason, idempotency_key, payload, created_at) "
            "VALUES (:run_id, :session_id, 'trace-1', 'completed', NULL, :key, '{}', CURRENT_TIMESTAMP)"
        ),
        {"run_id": run_id, "session_id": session_id, "key": key},
    )


def test_the_migration_drops_the_stray_global_constraint(postgres_database, postgres_url, monkeypatch):
    """The key of one session may be used by another session afterwards."""
    with postgres_database.begin() as conn:
        conn.execute(text(f"ALTER TABLE agent_runs ADD CONSTRAINT {LEGACY_CONSTRAINT} UNIQUE (idempotency_key)"))
        _insert_run(conn, "r1", "s1", "key-1")

    _upgrade_to_head(postgres_url, monkeypatch)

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


def test_the_migration_is_a_no_op_on_a_canonical_database(postgres_database, postgres_url, monkeypatch):
    """A database that already matches the revisions stays unchanged."""
    _upgrade_to_head(postgres_url, monkeypatch)

    inspector = inspect(postgres_database)
    assert inspector.get_unique_constraints("agent_runs") == []
    with postgres_database.begin() as conn:
        _insert_run(conn, "r1", "s1", "key-1")
        _insert_run(conn, "r2", "s2", "key-1")



@pytest.mark.parametrize("name", [None, LEGACY_CONSTRAINT])
def test_sqlite_rebuilds_legacy_table_without_the_global_key(tmp_path, monkeypatch, name):
    url = f"sqlite:///{tmp_path / 'legacy.db'}"
    engine = create_database_engine(url)
    table = Base.metadata.tables["agent_runs"].to_metadata(MetaData())
    table.append_constraint(UniqueConstraint("idempotency_key", name=name))
    try:
        table.create(engine)
        with engine.begin() as conn:
            _insert_run(conn, "r1", "s1", "key-1")

        _upgrade_to_head(url, monkeypatch, start="0005_tool_call_identity")

        with engine.begin() as conn:
            assert conn.execute(text("SELECT run_id FROM agent_runs")).all() == [("r1",)]
            _insert_run(conn, "r2", "s2", "key-1")
        with pytest.raises(IntegrityError):
            with engine.begin() as conn:
                _insert_run(conn, "r3", "s1", "key-1")
    finally:
        engine.dispose()
