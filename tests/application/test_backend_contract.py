"""The same use-case contract on every storage backend.

The scenarios below must produce the same observable result on the
in-memory demo store, on a SQLite file and on PostgreSQL.  A backend that
cannot keep up is a defect, not an excuse.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List

import pytest

from src.agent.contracts import AgentRun, ModelResponse, ModelToolCall, RunState
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.application import ApplicationError, ConfirmationService, SessionService, TurnInProgress, turn_fingerprint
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


class _BlockingModel:
    """A model that holds the call until the test lets it finish."""

    def __init__(self, response: ModelResponse):
        self.response = response
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()

    def complete(self, messages, tools=()):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(5)
        return self.response


def test_two_concurrent_requests_with_the_same_key_run_the_model_once(backend):
    model = _BlockingModel(ModelResponse(content="hello"))
    sessions = SessionService(
        uow_factory=backend.uow_factory,
        runtime_factory=lambda: AgentRuntime(model, ToolRegistry(default_world_tools())),
    )
    session = sessions.create_session(genre="fantasy")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            sessions.submit_turn,
            session_id=session.session_id,
            message="hi",
            trace_id="first",
            idempotency_key="turn-1",
        )
        assert model.entered.wait(5)
        with pytest.raises(TurnInProgress):
            sessions.submit_turn(
                session_id=session.session_id,
                message="hi",
                trace_id="second",
                idempotency_key="turn-1",
            )
        model.release.set()
        outcome = first.result(timeout=5)

    assert outcome["text"] == "hello"
    assert model.calls == 1


def test_a_request_with_a_reserved_key_does_not_run_the_model(backend):
    model, sessions, _ = _platform(backend, [ModelResponse(content="hello")])
    session = sessions.create_session(genre="fantasy")
    with backend.uow_factory() as uow:
        uow.runs.create(
            AgentRun(
                run_id="run-in-flight",
                session_id=session.session_id,
                trace_id="trace-old",
                state=RunState.RUNNING,
                idempotency_key="turn-1",
                request_fingerprint=turn_fingerprint("hi"),
                attempt_id="attempt-1",
            )
        )
        uow.commit()

    with pytest.raises(TurnInProgress):
        sessions.submit_turn(
            session_id=session.session_id,
            message="hi",
            trace_id="second",
            idempotency_key="turn-1",
        )

    assert len(model.calls) == 0


def test_the_memory_backend_does_not_replay_a_turn_that_will_roll_back():
    state = InMemoryState()
    backend = Backend("memory", lambda: InMemoryUnitOfWork(state))
    model, sessions, _ = _platform(backend, [ModelResponse(content="discarded"), ModelResponse(content="retry")])
    session = sessions.create_session(genre="fantasy")
    commit_started = threading.Event()
    allow_rollback = threading.Event()
    commits = {"count": 0}

    class FailingFinalCommit(InMemoryUnitOfWork):
        """Fails on the commit that writes the result, not on the reservation."""

        def commit(self):
            commits["count"] += 1
            if commits["count"] == 2:
                commit_started.set()
                assert allow_rollback.wait(5)
                raise RuntimeError("commit failed")
            return super().commit()

    failing = SessionService(uow_factory=lambda: FailingFinalCommit(state), runtime_factory=sessions.runtime_factory)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(failing.submit_turn, session_id=session.session_id, message="hello", trace_id="first", idempotency_key="turn")
        try:
            assert commit_started.wait(5)
        finally:
            allow_rollback.set()
        with pytest.raises(RuntimeError, match="commit failed"):
            first.result(timeout=5)
        # The failed attempt is known, so the same key may run again.
        outcome = sessions.submit_turn(session_id=session.session_id, message="hello", trace_id="retry", idempotency_key="turn")

    assert outcome["text"] == "retry"
    assert len(model.calls) == 2
    with backend.uow_factory() as uow:
        assert uow.runs.get(outcome["run_id"]) is not None
        assert [message.content for message in uow.messages.recent(session.session_id, 5)] == ["hello", "retry"]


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


def test_tool_audit_is_committed_once_without_argument_values(backend):
    _, sessions, confirmations = _platform(backend, [ModelResponse(tool_calls=[WRITE_CALL])])
    session = sessions.create_session(genre="fantasy")
    first = sessions.submit_turn(session_id=session.session_id, message="private story", trace_id="t1", idempotency_key="turn-1")
    confirmations.act(first["confirmation"]["confirmation_id"], approve=True, trace_id="t2")
    replay = sessions.submit_turn(session_id=session.session_id, message="private story", trace_id="t3", idempotency_key="turn-1")
    with backend.uow_factory() as uow:
        records = [row.model_dump(mode="json") for row in uow.runs.list_tool_calls(first["run_id"])]
    assert replay == first
    assert len(records) == 1
    events = sessions.run_events(first["run_id"])
    proposal = next(event for event in events if event["event"] == "tool_proposed")
    assert records[0]["call_id"] == proposal["event_id"]
    assert records[0]["risk_level"] == "write"
    assert "name" in records[0]["arguments"]["names"]
    assert records[0]["result"]["ok"] is True
    assert "Ada" not in str(records)
    assert "private story" not in str(records)


def test_tool_audit_rolls_back_with_transaction(backend):
    from src.agent.contracts import utc_now
    from src.persistence.ports import ToolCallRecord

    with pytest.raises(RuntimeError):
        with backend.uow_factory() as uow:
            uow.runs.record_tool_call(ToolCallRecord(run_id="run", call_id="call", name="test", created_at=utc_now()))
            raise RuntimeError("rollback")
    with backend.uow_factory() as uow:
        assert list(uow.runs.list_tool_calls("run")) == []


@pytest.mark.parametrize("last_name,last_args,last_code", [
    ("private unknown name", "{}", "unknown_tool"),
    ("query_world_state", "{private malformed JSON", "invalid_arguments"),
])
def test_audit_records_distinct_results_for_reused_model_id(backend, last_name, last_args, last_code):
    calls = [
        ModelToolCall(id="private model identifier", name="query_world_state", arguments_raw='{"entity_name":"secret"}'),
        ModelToolCall(id="private model identifier", name=last_name, arguments_raw=last_args),
    ]
    _, sessions, _ = _platform(backend, [ModelResponse(tool_calls=calls)])
    session = sessions.create_session(genre="fantasy")
    result = sessions.submit_turn(session_id=session.session_id, message="hi", trace_id="trace")
    with backend.uow_factory() as uow:
        records = list(uow.runs.list_tool_calls(result["run_id"]))
    events = [event for event in sessions.run_events(result["run_id"]) if event["event"] == "tool_proposed"]
    assert [row.call_id for row in records] == [event["event_id"] for event in events]
    assert records[0].result["ok"] is True
    assert records[1].result == {
        "ok": False,
        "elapsed_ms": None,
        "error": {
            "code": last_code,
            "stage": "tool_lookup" if last_code == "unknown_tool" else "tool_validation",
            "retryable": False,
        },
    }
    assert records[0].arguments == {"names": ["entity_name"], "truncated": False}
    assert records[1].arguments == {"names": [], "truncated": False}
    assert "private" not in str(records)
    assert "secret" not in str(records)


def test_audit_keeps_the_proposal_order_when_the_clock_repeats(backend):
    """Two proposals that share a clock reading are still read back in order."""
    from src.agent.contracts import utc_now
    from src.agent.runtime import ToolAttempt
    from src.application.audit import audit_records

    # The identifiers sort the other way round, so an unordered read
    # would return them swapped.
    same_moment = utc_now()
    attempts = [
        ToolAttempt("zzz-first-proposal", same_moment, name="query_world_state", outcome={"ok": True}),
        ToolAttempt("aaa-second-proposal", same_moment, name="query_world_state", outcome={"ok": False}),
    ]
    with backend.uow_factory() as uow:
        for record in audit_records("audit-run", attempts):
            uow.runs.record_tool_call(record)
        uow.commit()
    with backend.uow_factory() as uow:
        records = list(uow.runs.list_tool_calls("audit-run"))
    assert [row.call_id for row in records] == ["zzz-first-proposal", "aaa-second-proposal"]
    assert records[0].created_at < records[1].created_at


def test_audit_caps_registered_argument_names_before_writing(backend):
    import json

    from src.agent.contracts import utc_now
    from src.agent.runtime import ToolAttempt
    from src.application.audit import MAX_ARGUMENT_BYTES, audit_records

    names = tuple(f"{index:03d}-" + "\u6545" * 100 for index in range(50))
    attempt = ToolAttempt("audit-event", utc_now(), name="registered", argument_names=names)
    (record,) = audit_records("audit-run", [attempt])
    with backend.uow_factory() as uow:
        uow.runs.record_tool_call(record)
        uow.commit()
    with backend.uow_factory() as uow:
        (stored,) = uow.runs.list_tool_calls("audit-run")
    assert stored.arguments["truncated"]
    retained = stored.arguments["names"]
    assert 0 < len(retained) < len(names)
    assert tuple(retained) == names[:len(retained)]
    assert len(json.dumps(stored.arguments).encode("utf-8")) <= MAX_ARGUMENT_BYTES
    assert stored.result is None
