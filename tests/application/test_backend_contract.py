"""The same use-case contract on every storage backend.

The scenarios below must produce the same observable result on the
in-memory demo store, on a SQLite file and on PostgreSQL.  A backend that
cannot keep up is a defect, not an excuse.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Callable, List

import pytest

from src.agent.contracts import ModelResponse, ModelToolCall, RunState
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.application import ApplicationError, ConfirmationService, SessionService
from src.persistence.db import create_database_engine
from src.persistence.models import Base
from src.persistence.repositories import InMemoryState, InMemoryUnitOfWork, SqlAlchemyUnitOfWork

WRITE_CALL = ModelToolCall(
    id="c1",
    name="update_world_state",
    arguments_raw=(
        '{"operation":"upsert_entity","name":"Ada","entity_type":"person",'
        '"expected_world_version":0,"idempotency_key":"write-1"}'
    ),
)

BACKENDS = ["memory", "sqlite"]
if os.getenv("TEST_DATABASE_URL", "").strip():
    BACKENDS.append("postgres")


class Backend:
    """One storage backend behind the same unit of work contract."""

    def __init__(self, name: str, uow_factory: Callable[[], Any]):
        self.name = name
        self.uow_factory = uow_factory


@pytest.fixture(params=BACKENDS)
def backend(request, tmp_path):
    if request.param == "memory":
        state = InMemoryState()
        return Backend("memory", lambda: InMemoryUnitOfWork(state))
    if request.param == "sqlite":
        url = f"sqlite:///{tmp_path / 'contract.db'}"
        engine = create_database_engine(url)
        Base.metadata.create_all(engine)
        return Backend("sqlite", lambda: SqlAlchemyUnitOfWork(engine))
    engine = request.getfixturevalue("postgres_database")
    return Backend("postgres", lambda: SqlAlchemyUnitOfWork(engine))


def _platform(backend: Backend, responses=()):
    """Return the use cases over one backend."""
    model = FakeAgentModel(responses)
    sessions = SessionService(
        uow_factory=backend.uow_factory,
        runtime_factory=lambda: AgentRuntime(model, ToolRegistry(default_world_tools())),
    )
    confirmations = ConfirmationService(uow_factory=backend.uow_factory)
    return model, sessions, confirmations


class _FailingConfirmations:
    """Fails when the confirmation is acted on, after the world was written."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def act_once(self, confirmation_id, *, status, acted_at):
        raise RuntimeError("the storage failed while acting on the confirmation")


class _FailingUnitOfWork:
    """A unit of work whose confirmation repository always fails."""

    def __init__(self, inner):
        self._inner = inner

    def __enter__(self):
        self._inner.__enter__()
        self.sessions = self._inner.sessions
        self.messages = self._inner.messages
        self.runs = self._inner.runs
        self.worlds = self._inner.worlds
        self.documents = self._inner.documents
        self.confirmations = _FailingConfirmations(self._inner.confirmations)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return self._inner.__exit__(exc_type, exc_value, traceback)

    def commit(self):
        return self._inner.commit()

    def rollback(self):
        return self._inner.rollback()


def test_a_turn_is_committed_with_its_run_and_messages(backend):
    _, sessions, _ = _platform(backend, [ModelResponse(content="hello")])
    session = sessions.create_session(genre="fantasy")

    outcome = sessions.submit_turn(session_id=session.session_id, message="hi", trace_id="trace-1")

    assert outcome["state"] == "completed"
    assert outcome["text"] == "hello"
    with backend.uow_factory() as uow:
        run = uow.runs.get(outcome["run_id"])
        messages = uow.messages.recent(session.session_id, 10)
    assert run is not None
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "hi"
    assert messages[1].content == "hello"


def test_an_idempotent_retry_replays_the_stored_snapshot(backend):
    model, sessions, _ = _platform(backend, [ModelResponse(content="hello")])
    session = sessions.create_session(genre="fantasy")

    first = sessions.submit_turn(session_id=session.session_id, message="hi", trace_id="trace-1", idempotency_key="turn-1")
    second = sessions.submit_turn(session_id=session.session_id, message="hi", trace_id="trace-2", idempotency_key="turn-1")

    assert second == first
    assert len(model.calls) == 1


def test_the_same_key_is_allowed_in_another_session(backend):
    _, sessions, _ = _platform(backend, [ModelResponse(content="a"), ModelResponse(content="b")])
    first = sessions.create_session(genre="fantasy")
    second = sessions.create_session(genre="fantasy")

    one = sessions.submit_turn(session_id=first.session_id, message="hi", trace_id="t1", idempotency_key="shared")
    two = sessions.submit_turn(session_id=second.session_id, message="hi", trace_id="t2", idempotency_key="shared")

    assert one["run_id"] != two["run_id"]


def test_approval_writes_the_world_the_run_and_the_session(backend):
    _, sessions, confirmations = _platform(backend, [ModelResponse(tool_calls=[WRITE_CALL])])
    session = sessions.create_session(genre="fantasy")
    outcome = sessions.submit_turn(session_id=session.session_id, message="add Ada", trace_id="t1")
    confirmation_id = outcome["confirmation"]["confirmation_id"]

    result = confirmations.act(confirmation_id, approve=True)

    assert result.status == "approved"
    assert result.world_version == 1
    with backend.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        run = uow.runs.get(outcome["run_id"])
        stored = uow.confirmations.get(confirmation_id)
        summary = uow.sessions.get(session.session_id)
    assert world.version == 1
    assert [node["key"] for node in world.snapshot["nodes"]] == ["ada"]
    assert run.state == RunState.COMPLETED
    assert stored.proposal.status == "approved"
    assert stored.acted_at is not None
    assert summary.world_version == 1


def test_rejection_leaves_the_world_untouched(backend):
    _, sessions, confirmations = _platform(backend, [ModelResponse(tool_calls=[WRITE_CALL])])
    session = sessions.create_session(genre="fantasy")
    outcome = sessions.submit_turn(session_id=session.session_id, message="add Ada", trace_id="t1")
    confirmation_id = outcome["confirmation"]["confirmation_id"]

    result = confirmations.act(confirmation_id, approve=False)

    assert result.status == "rejected"
    assert result.world_version is None
    with backend.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        run = uow.runs.get(outcome["run_id"])
    assert world.version == 0
    assert run.state == RunState.FAILED
    assert run.termination_reason.value == "confirmation_rejected"


def test_a_confirmation_is_acted_exactly_once(backend):
    _, sessions, confirmations = _platform(backend, [ModelResponse(tool_calls=[WRITE_CALL])])
    session = sessions.create_session(genre="fantasy")
    outcome = sessions.submit_turn(session_id=session.session_id, message="add Ada", trace_id="t1")
    confirmation_id = outcome["confirmation"]["confirmation_id"]
    confirmations.act(confirmation_id, approve=False)

    with pytest.raises(ApplicationError) as excinfo:
        confirmations.act(confirmation_id, approve=True)

    assert excinfo.value.code == "confirmation_already_acted"


def test_a_stale_world_version_is_refused(backend):
    _, sessions, confirmations = _platform(backend, [ModelResponse(tool_calls=[WRITE_CALL]), ModelResponse(tool_calls=[WRITE_CALL])])
    session = sessions.create_session(genre="fantasy")
    first = sessions.submit_turn(session_id=session.session_id, message="add Ada", trace_id="t1")
    confirmations.act(first["confirmation"]["confirmation_id"], approve=True)
    second = sessions.submit_turn(session_id=session.session_id, message="add Ada again", trace_id="t2")

    with pytest.raises(ApplicationError) as excinfo:
        confirmations.act(second["confirmation"]["confirmation_id"], approve=True)

    assert excinfo.value.code == "world_version_conflict"
    with backend.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
    assert world.version == 1


def test_a_failure_during_approval_leaves_no_half_written_world(backend):
    """The world write and the confirmation are one unit of work."""
    _, sessions, confirmations = _platform(backend, [ModelResponse(tool_calls=[WRITE_CALL])])
    session = sessions.create_session(genre="fantasy")
    outcome = sessions.submit_turn(session_id=session.session_id, message="add Ada", trace_id="t1")
    confirmation_id = outcome["confirmation"]["confirmation_id"]
    failing = ConfirmationService(uow_factory=lambda: _FailingUnitOfWork(backend.uow_factory()))

    with pytest.raises(RuntimeError):
        failing.act(confirmation_id, approve=True)

    with backend.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        stored = uow.confirmations.get(confirmation_id)
    assert world.version == 0
    assert world.snapshot["nodes"] == []
    assert stored.proposal.status == "pending"
    assert stored.acted_at is None


def test_an_approval_and_a_rejection_at_the_same_time_apply_once(backend):
    """Exactly one of the two decisions takes effect."""
    _, sessions, confirmations = _platform(backend, [ModelResponse(tool_calls=[WRITE_CALL])])
    session = sessions.create_session(genre="fantasy")
    outcome = sessions.submit_turn(session_id=session.session_id, message="add Ada", trace_id="t1")
    confirmation_id = outcome["confirmation"]["confirmation_id"]
    decided: List[Any] = []
    refused: List[Exception] = []

    def decide(approve: bool) -> None:
        try:
            decided.append(confirmations.act(confirmation_id, approve=approve))
        except Exception as exc:  # noqa: BLE001 - the loser may fail in different ways
            refused.append(exc)

    threads = [threading.Thread(target=decide, args=(True,)), threading.Thread(target=decide, args=(False,))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(decided) == 1
    assert len(refused) == 1
    assert isinstance(refused[0], ApplicationError)
    assert refused[0].code in {"confirmation_already_acted", "world_version_conflict"}
    with backend.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        stored = uow.confirmations.get(confirmation_id)
    assert stored.proposal.status in {"approved", "rejected"}
    assert stored.acted_at is not None
    assert world.version == (1 if stored.proposal.status == "approved" else 0)
