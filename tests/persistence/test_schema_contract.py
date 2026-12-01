"""The ORM and the Alembic revisions must describe the same database."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import inspect

from src.persistence.db import create_database_engine
from src.persistence.models import Base
from src.persistence.schema import schema_fingerprint

REPO_ROOT = Path(__file__).resolve().parents[2]


def _upgrade_to_head(database_url: str) -> None:
    """Create the schema through the published revisions."""
    try:
        from alembic import command
        from alembic.config import Config
    except ImportError as exc:
        pytest.skip(f"alembic is not installed: {exc}")

    os.environ["DATABASE_URL"] = database_url
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    command.upgrade(config, "head")


@pytest.fixture
def two_databases(tmp_path, monkeypatch):
    """Return one database per creation path, both empty."""
    orm_url = f"sqlite:///{tmp_path / 'orm.db'}"
    engine = create_database_engine(orm_url)
    Base.metadata.create_all(engine)
    engine.dispose()

    revision_url = f"sqlite:///{tmp_path / 'revisions.db'}"
    monkeypatch.setenv("DATABASE_URL", revision_url)
    _upgrade_to_head(revision_url)
    return orm_url, revision_url


def test_both_creation_paths_describe_the_same_schema(two_databases):
    orm_url, revision_url = two_databases

    from_orm = schema_fingerprint(create_database_engine(orm_url))
    from_revisions = schema_fingerprint(create_database_engine(revision_url))

    assert from_orm == from_revisions


def test_the_idempotency_key_is_unique_per_session_in_both_schemas(two_databases):
    orm_url, revision_url = two_databases

    for url in (orm_url, revision_url):
        inspector = inspect(create_database_engine(url))
        unique_columns = {
            tuple(constraint["column_names"] or ())
            for constraint in inspector.get_unique_constraints("agent_runs")
        } | {
            tuple(index["column_names"] or ())
            for index in inspector.get_indexes("agent_runs")
            if index.get("unique")
        }
        assert ("session_id", "idempotency_key") in unique_columns
        assert ("idempotency_key",) not in unique_columns
