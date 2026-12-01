"""Shared fixtures for the application use-case tests."""
from __future__ import annotations

from typing import Iterable, List

import pytest

from src.agent.contracts import AgentRun, ModelResponse, RunState, utc_now
from src.agent.runtime import AgentRuntime
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.application import ConfirmationService, SessionService
from src.persistence.ports import ConfirmationRecord
from src.persistence.repositories import InMemoryState, InMemoryUnitOfWork


class TrackingUnitOfWork(InMemoryUnitOfWork):
    """In-memory unit of work that counts how many transactions are open."""

    open_transactions = 0

    def __enter__(self):
        type(self).open_transactions += 1
        return super().__enter__()

    def __exit__(self, exc_type, exc_value, traceback):
        type(self).open_transactions -= 1
        return super().__exit__(exc_type, exc_value, traceback)


class RecordingModel:
    """Fake model that records the open transaction count of every call."""

    def __init__(self, responses: Iterable[ModelResponse]):
        self._responses: List[ModelResponse] = list(responses)
        self.open_transactions_per_call: List[int] = []

    def complete(self, messages, tools=()):
        self.open_transactions_per_call.append(TrackingUnitOfWork.open_transactions)
        if not self._responses:
            raise AssertionError("the model was called more often than expected")
        return self._responses.pop(0)


class Platform:
    """The use cases under test, sharing one in-memory storage."""

    def __init__(self, responses: Iterable[ModelResponse] = ()):
        self.state = InMemoryState()
        self.model = RecordingModel(responses)
        self.uow_factory = lambda: TrackingUnitOfWork(self.state)
        self.sessions = SessionService(
            uow_factory=self.uow_factory,
            runtime_factory=lambda: AgentRuntime(self.model, ToolRegistry(default_world_tools())),
        )
        self.confirmations = ConfirmationService(uow_factory=self.uow_factory)

    def store_pending_confirmation(self, proposal) -> None:
        """Persist a run that waits for the given proposal."""
        with self.uow_factory() as uow:
            uow.runs.create(
                AgentRun(
                    run_id=proposal.run_id,
                    session_id=proposal.session_id,
                    trace_id="trace-1",
                    state=RunState.AWAITING_CONFIRMATION,
                )
            )
            uow.confirmations.create(ConfirmationRecord(proposal=proposal, created_at=utc_now()))
            uow.commit()


@pytest.fixture(autouse=True)
def _reset_transaction_counter():
    TrackingUnitOfWork.open_transactions = 0


@pytest.fixture
def make_platform():
    """Return a factory for the use cases under test."""

    def _make(responses: Iterable[ModelResponse] = ()) -> Platform:
        return Platform(responses)

    return _make
