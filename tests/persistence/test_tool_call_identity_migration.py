"""Exercise the SQLite and PostgreSQL audit migration with existing data."""
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text

from src.persistence.db import create_database_engine


REPO_ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = "0004_agent_run_idempotency_scope"
OLD_UNIQUE = "uq_tool_call_idempotency"
INSERT = text("""
    INSERT INTO tool_calls (call_id, run_id, name, arguments, result, idempotency_key, created_at)
    VALUES (:id, 'run-1', 'update_world_state', '{"old": 42}', '{"ok": true}', :key, CURRENT_TIMESTAMP)
""")


def _round_trip(engine, url, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    command.upgrade(config, PREVIOUS)
    with engine.begin() as conn:
        conn.execute(INSERT, {"id": "legacy", "key": "old-key"})
    command.upgrade(config, "head")

    inspector = inspect(engine)
    assert OLD_UNIQUE not in {item["name"] for item in inspector.get_unique_constraints("tool_calls")}
    assert inspector.get_pk_constraint("tool_calls")["constrained_columns"] == ["call_id"]
    assert "ix_tool_calls_run_id" in {item["name"] for item in inspector.get_indexes("tool_calls")}
    with engine.begin() as conn:
        assert conn.execute(text("SELECT risk_level FROM tool_calls")).scalar_one() == "unknown"
        for call_id in ("attempt-a", "attempt-b"):
            conn.execute(INSERT, {"id": call_id, "key": None})

    command.downgrade(config, PREVIOUS)
    inspector = inspect(engine)
    assert OLD_UNIQUE in {item["name"] for item in inspector.get_unique_constraints("tool_calls")}
    assert "risk_level" not in {item["name"] for item in inspector.get_columns("tool_calls")}
    with engine.connect() as conn:
        legacy = conn.execute(text("""
            SELECT idempotency_key, arguments, result FROM tool_calls WHERE call_id = 'legacy'
        """)).one()
        assert legacy.idempotency_key == "old-key"
        assert "42" in str(legacy.arguments)
        assert "ok" in str(legacy.result)
        assert conn.execute(text("SELECT COUNT(*) FROM tool_calls")).scalar_one() == 3
    command.upgrade(config, "head")


def test_sqlite_tool_call_audit_migration(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'legacy.db'}"
    engine = create_database_engine(url)
    try:
        _round_trip(engine, url, monkeypatch)
    finally:
        engine.dispose()


def test_postgres_tool_call_audit_migration(postgres_database, postgres_url, monkeypatch):
    # The fixture creates the current ORM tables. Rewind to an empty database
    # so the test exercises the actual migration chain from 0001.
    from src.persistence.models import Base

    Base.metadata.drop_all(postgres_database)
    _round_trip(postgres_database, postgres_url, monkeypatch)
