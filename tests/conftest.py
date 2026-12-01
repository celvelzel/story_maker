"""Shared pytest configuration for the StoryWeaver test suite.

Collection guards live next to the tests they protect: optional dependencies are
skipped inside the test module itself, so an absent package can never abort the
whole collection.
"""

import pytest


@pytest.fixture(autouse=True)
def isolated_game_saves(monkeypatch, tmp_path):
    """Run automatic saves without touching a developer's playthroughs."""
    from config import settings

    monkeypatch.setattr(settings, "KG_SAVE_DIR", tmp_path / "saves")


@pytest.fixture
def postgres_url() -> str:
    """The URL of a disposable PostgreSQL database for cross-backend tests."""
    import os

    url = os.getenv("TEST_DATABASE_URL", "").strip()
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping the PostgreSQL contract")
    return url


@pytest.fixture(scope="module")
def qdrant_url() -> str:
    """The URL of a disposable Qdrant server for the vector store contract."""
    import os

    url = os.getenv("TEST_QDRANT_URL", "").strip()
    if not url:
        pytest.skip("TEST_QDRANT_URL is not set; skipping the Qdrant contract")
    return url


@pytest.fixture
def postgres_database(postgres_url):
    """Return an engine on an empty PostgreSQL database and a reset helper.

    The database is disposable: every test that uses it starts from the
    tables of the current ORM, and nothing outside this database is touched.
    """
    from sqlalchemy import text

    from src.persistence.db import create_database_engine
    from src.persistence.models import Base

    try:
        engine = create_database_engine(postgres_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except ImportError as exc:
        pytest.skip(f"the PostgreSQL driver is not installed: {exc}")

    def _reset() -> None:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "DROP TABLE IF EXISTS agent_runs, tool_calls, world_states, "
                    "confirmations, documents, messages, sessions CASCADE"
                )
            )
            conn.execute(text("DROP TABLE IF EXISTS alembic_version CASCADE"))
        Base.metadata.create_all(engine)

    _reset()
    yield engine
    engine.dispose()
