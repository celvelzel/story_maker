from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event

import pytest
from sqlalchemy import text

from src.agent.contracts import AgentRun, ConfirmationProposal, RunState
from src.persistence.db import create_database_engine
from src.persistence.models import Base
from src.persistence.ports import ConfirmationRecord, DocumentVersionRecord, SessionRecord, WorldStateRecord
from src.persistence.repositories import InMemoryUnitOfWork, SqlAlchemyUnitOfWork, InMemoryState


@pytest.fixture(params=["memory", "sqlite"])
def uow_factory(request, tmp_path):
    if request.param == "memory":
        state = InMemoryState()
        return lambda: InMemoryUnitOfWork(state)
    engine = create_database_engine(f"sqlite:///{tmp_path / 'repo.db'}")
    Base.metadata.create_all(engine)
    return lambda: SqlAlchemyUnitOfWork(engine)


def _session(session_id="s1"):
    now = datetime.now(timezone.utc)
    return SessionRecord(session_id=session_id, genre="fantasy", created_at=now, updated_at=now)


def test_repositories_round_trip_idempotent_run_and_world_version(uow_factory):
    with uow_factory() as uow:
        uow.sessions.create(_session())
        uow.worlds.save(WorldStateRecord(session_id="s1", version=0, snapshot={"nodes": []}, updated_at=datetime.now(timezone.utc)), expected_version=0)
        run = AgentRun(run_id="r1", session_id="s1", trace_id="t1", idempotency_key="turn-1")
        uow.runs.create(run)
        uow.commit()

    with uow_factory() as uow:
        assert uow.runs.find_by_idempotency("s1", "turn-1").run_id == "r1"
        uow.worlds.save(WorldStateRecord(session_id="s1", version=1, snapshot={"nodes": [{"key": "ada"}]}, updated_at=datetime.now(timezone.utc)), expected_version=0)
        uow.commit()

    with uow_factory() as uow:
        assert uow.worlds.get("s1").version == 1
        with pytest.raises(ValueError, match="world version conflict"):
            uow.worlds.save(WorldStateRecord(session_id="s1", version=2, snapshot={}, updated_at=datetime.now(timezone.utc)), expected_version=0)


def test_confirmation_act_once_is_atomic(uow_factory):
    now = datetime.now(timezone.utc)
    proposal = ConfirmationProposal(
        confirmation_id="c1", run_id="r1", session_id="s1", tool_call_id="call-1", tool_name="update_world_state",
        canonical_arguments={"operation": "upsert_entity", "name": "Ada", "entity_type": "person"},
        proposal_hash="a" * 16, expected_world_version=0, idempotency_key="write-1", expires_at=now + timedelta(minutes=5),
    )
    with uow_factory() as uow:
        uow.sessions.create(_session())
        uow.confirmations.create(ConfirmationRecord(proposal=proposal, created_at=now))
        uow.commit()

    with uow_factory() as uow:
        acted = uow.confirmations.act_once("c1", status="approved", acted_at=now)
        assert acted.proposal.status == "approved"
        uow.commit()

    with uow_factory() as uow:
        with pytest.raises(ValueError, match="only be acted once"):
            uow.confirmations.act_once("c1", status="rejected", acted_at=now)


def test_document_repository_round_trip_and_status(uow_factory):
    now = datetime.now(timezone.utc)
    record = DocumentVersionRecord(version_id="v1", world_id="w1", document_id="d1", filename="lore.md", media_type="text/markdown", status="pending", checksum="c" * 64, config_fingerprint="f" * 16, created_at=now)
    with uow_factory() as uow:
        uow.documents.create(record)
        uow.documents.update_status("v1", status="active")
        uow.commit()
    with uow_factory() as uow:
        assert uow.documents.find_active("w1", "d1", "c" * 64, "f" * 16).version_id == "v1"


def test_leaving_a_unit_of_work_without_commit_discards_writes(uow_factory):
    with uow_factory() as uow:
        uow.sessions.create(_session())

    with uow_factory() as uow:
        assert uow.sessions.get("s1") is None


@pytest.mark.parametrize("url", ["sqlite://", "sqlite:///:memory:"])
def test_memory_sqlite_lends_its_connection_to_one_transaction_at_a_time(url):
    engine = create_database_engine(url)
    reader_started = Event()

    def read():
        reader_started.set()
        with engine.connect() as connection:
            return connection.scalar(text("SELECT value FROM sample"))

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with engine.begin() as writer:
                writer.execute(text("CREATE TABLE sample (value INTEGER)"))
                writer.execute(text("INSERT INTO sample VALUES (42)"))
                pending_read = pool.submit(read)
                assert reader_started.wait(5)
                with pytest.raises(TimeoutError):
                    pending_read.result(timeout=0.1)
            assert pending_read.result(timeout=5) == 42
    finally:
        engine.dispose()
