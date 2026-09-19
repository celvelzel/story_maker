"""Database engine factory; no global connection is opened during import."""
from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


def create_database_engine(url: str = "sqlite:///./storyweaver.db") -> Engine:
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    return create_engine(url, future=True, pool_pre_ping=True, **kwargs)
