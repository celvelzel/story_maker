"""The reservation that keeps one idempotency key on one turn.

The key is claimed before the model runs, so a duplicate request waits
for the run that holds it instead of paying for a second model call.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import List

import pytest

from src.agent.contracts import AgentRun, ModelResponse, RunState, utc_now
from src.agent.runtime import AgentRuntime
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.application import ApplicationError, SessionService, TurnInProgress, turn_fingerprint
from src.persistence.repositories import InMemoryState, InMemoryUnitOfWork


class CountingModel:
    """A model that answers from a queue and counts its calls."""

    def __init__(self, responses: List[ModelResponse]):
        self._responses = list(responses)
        self.calls = 0

    def complete(self, messages, tools=()):
        self.calls += 1
        return self._responses.pop(0)


class BlockingModel(CountingModel):
    """A model that holds the call until the test lets it finish."""

    def __init__(self, responses: List[ModelResponse]):
        super().__init__(responses)
        self.entered = threading.Event()
        self.release = threading.Event()

    def complete(self, messages, tools=()):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(5)
        return self._responses.pop(0)


def _platform(model) -> SessionService:
    state = InMemoryState()
    return SessionService(
        uow_factory=lambda: InMemoryUnitOfWork(state),
        runtime_factory=lambda: AgentRuntime(model, ToolRegistry(default_world_tools())),
    )


def test_a_duplicate_request_waits_for_the_run_that_holds_the_key():
    model = BlockingModel([ModelResponse(content="hello")])
    sessions = _platform(model)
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
        with pytest.raises(TurnInProgress) as excinfo:
            sessions.submit_turn(
                session_id=session.session_id,
                message="hi",
                trace_id="second",
                idempotency_key="turn-1",
            )
        model.release.set()
        outcome = first.result(timeout=5)

    assert excinfo.value.run_id == outcome["run_id"]
    assert excinfo.value.code == "turn_in_progress"
    assert outcome["text"] == "hello"
    assert model.calls == 1


def test_the_same_key_with_a_different_content_is_refused():
    model = CountingModel([ModelResponse(content="hello")])
    sessions = _platform(model)
    session = sessions.create_session(genre="fantasy")
    sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="first",
        idempotency_key="turn-1",
    )

    with pytest.raises(ApplicationError) as excinfo:
        sessions.submit_turn(
            session_id=session.session_id,
            message="something else",
            trace_id="second",
            idempotency_key="turn-1",
        )

    assert excinfo.value.code == "idempotency_conflict"
    assert model.calls == 1


def test_a_finished_turn_is_replayed_under_the_same_key():
    model = CountingModel([ModelResponse(content="hello")])
    sessions = _platform(model)
    session = sessions.create_session(genre="fantasy")

    first = sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="first",
        idempotency_key="turn-1",
    )
    second = sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="second",
        idempotency_key="turn-1",
    )

    assert second == first
    assert model.calls == 1


def test_a_failed_turn_may_be_run_again_under_the_same_key():
    # An empty answer fails the turn; the failure is known, so the client
    # may run it again.
    model = CountingModel([ModelResponse(), ModelResponse(content="hello")])
    sessions = _platform(model)
    session = sessions.create_session(genre="fantasy")

    failed = sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="first",
        idempotency_key="turn-1",
    )
    retried = sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="second",
        idempotency_key="turn-1",
    )

    assert failed["state"] == "failed"
    assert retried["state"] == "completed"
    assert retried["text"] == "hello"
    assert model.calls == 2


def test_an_abandoned_reservation_is_not_run_again():
    model = CountingModel([ModelResponse(content="hello")])
    sessions = _platform(model)
    session = sessions.create_session(genre="fantasy")
    with sessions.uow_factory() as uow:
        uow.runs.create(
            AgentRun(
                run_id="run-old",
                session_id=session.session_id,
                trace_id="trace-old",
                state=RunState.RUNNING,
                idempotency_key="turn-1",
                request_fingerprint=turn_fingerprint("hi"),
                attempt_id="attempt-old",
                started_at=utc_now() - timedelta(seconds=600),
            )
        )
        uow.commit()

    with pytest.raises(ApplicationError) as excinfo:
        sessions.submit_turn(
            session_id=session.session_id,
            message="hi",
            trace_id="second",
            idempotency_key="turn-1",
        )

    assert excinfo.value.code == "turn_outcome_unknown"
    assert model.calls == 0


def test_a_turn_without_a_key_is_never_blocked():
    model = CountingModel([ModelResponse(content="one"), ModelResponse(content="two")])
    sessions = _platform(model)
    session = sessions.create_session(genre="fantasy")

    first = sessions.submit_turn(session_id=session.session_id, message="hi", trace_id="first")
    second = sessions.submit_turn(session_id=session.session_id, message="hi", trace_id="second")

    assert first["run_id"] != second["run_id"]
    assert model.calls == 2
