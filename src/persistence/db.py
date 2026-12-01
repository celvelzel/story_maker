"""Database engine factory; no global connection is opened during import."""
from __future__ import annotations

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.pool import QueuePool


def create_database_engine(url: str = "sqlite:///./storyweaver.db") -> Engine:
    database_url = make_url(url)
    is_sqlite = database_url.get_backend_name() == "sqlite"
    kwargs = {"connect_args": {"check_same_thread": False}} if is_sqlite else {}
    is_memory = (
        database_url.database in {None, "", ":memory:", "file::memory:"}
        or database_url.query.get("mode") == "memory"
    )
    if is_sqlite and is_memory:
        # Keep the one connection that owns the database, but lend it to
        # only one transaction at a time.
        kwargs.update(poolclass=QueuePool, pool_size=1, max_overflow=0)
    engine = create_engine(database_url, future=True, pool_pre_ping=True, **kwargs)
    if is_sqlite:
        _use_immediate_transactions(engine)
    return engine


def _use_immediate_transactions(engine: Engine) -> None:
    """Make SQLite take the write lock when a transaction starts.

    SQLite has no row locks and starts a transaction as a reader, so a
    second writer would either fail with a stale snapshot or write over the
    first one.  Beginning immediately makes a writer wait for the lock,
    which is the behaviour the other backends already have.
    """

    @event.listens_for(engine, "connect")
    def _disable_pysqlite_begin(dbapi_connection, connection_record):
        dbapi_connection.isolation_level = None

    @event.listens_for(engine, "begin")
    def _begin_immediate(connection):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
