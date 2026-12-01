"""Session and turn use cases.

A turn spans two transactions on purpose: the read transaction closes
before the Agent runs, so a slow model call never holds a database
connection, and the run, its messages and its proposal are written in one
commit afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, NotRequired, Optional, TypedDict, cast
from uuid import uuid4

from src.agent.contracts import utc_now
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.engine.world_state_service import WorldStateGateway
from src.persistence.ports import ConfirmationRecord, DuplicateIdempotencyKey, MessageRecord, SessionRecord, UnitOfWork

from .errors import ApplicationError
from .world import record_from_world, world_from_record

RECENT_MESSAGE_LIMIT = 6


class TurnPayload(TypedDict):
    """Snapshot of one turn.

    This is the document stored on the run, so an idempotent retry replays
    exactly the same body.  ``events`` is missing on runs that were stored
    before the event snapshot existed.
    """

    run_id: str
    trace_id: str
    state: str
    termination_reason: NotRequired[Optional[str]]
    text: NotRequired[Optional[str]]
    confirmation: NotRequired[Optional[Dict[str, Any]]]
    tool_results: NotRequired[List[Dict[str, Any]]]
    events: NotRequired[List[Dict[str, Any]]]


@dataclass(frozen=True)
class SessionSummary:
    """The public view of one session."""

    session_id: str
    genre: str
    world_version: int
    created_at: datetime


@dataclass(frozen=True)
class RunTrace:
    """The redacted trace of one run."""

    run_id: str
    trace_id: str
    state: str
    step_count: int
    termination_reason: Optional[str]
    events: List[Dict[str, Any]]


class SessionService:
    """Owns the session aggregate and the runs it produces."""

    def __init__(
        self,
        *,
        uow_factory: Callable[[], UnitOfWork],
        runtime_factory: Callable[[], AgentRuntime],
        retriever: Any | None = None,
    ):
        self.uow_factory = uow_factory
        self.runtime_factory = runtime_factory
        self.retriever = retriever

    def create_session(self, *, genre: str, user_id: Optional[str] = None) -> SessionSummary:
        """Create a session together with its empty world."""
        now = utc_now()
        session_id = str(uuid4())
        session = SessionRecord(
            session_id=session_id,
            user_id=user_id,
            genre=genre,
            created_at=now,
            updated_at=now,
        )
        world = WorldStateGateway()
        with self.uow_factory() as uow:
            uow.sessions.create(session)
            uow.worlds.save(record_from_world(session_id, world), expected_version=0)
            uow.commit()
        return SessionSummary(
            session_id=session_id,
            genre=genre,
            world_version=world.version,
            created_at=now,
        )

    def get_session(self, session_id: str, *, trace_id: Optional[str] = None) -> SessionSummary:
        """Read the session summary and the version of its world."""
        with self.uow_factory() as uow:
            session = uow.sessions.get(session_id)
            world = uow.worlds.get(session_id)
        if not session or not world:
            raise ApplicationError("not_found", "Session not found", trace_id=trace_id)
        return SessionSummary(
            session_id=session_id,
            genre=session.genre,
            world_version=world.version,
            created_at=session.created_at,
        )

    def submit_turn(
        self,
        *,
        session_id: str,
        message: str,
        trace_id: str,
        idempotency_key: Optional[str] = None,
    ) -> TurnPayload:
        """Run one turn and persist its outcome.

        The session state is read in its own transaction and the Agent runs
        outside of it.  The run, the messages of the turn and the proposal
        are written together afterwards.
        """
        with self.uow_factory() as uow:
            session = uow.sessions.get(session_id)
            world_record = uow.worlds.get(session_id)
            existing = uow.runs.find_by_idempotency(session_id, idempotency_key) if idempotency_key else None
            recent = uow.messages.recent(session_id, RECENT_MESSAGE_LIMIT) if session else []
        if not session or not world_record:
            raise ApplicationError("not_found", "Session not found", trace_id=trace_id)
        if existing and existing.response_payload:
            return cast(TurnPayload, existing.response_payload)

        run_id = str(uuid4())
        world = world_from_record(world_record)
        result = self.runtime_factory().run(
            session_id=session_id,
            user_input=message,
            tool_context=ToolContext(session_id, run_id, world, trace_id, self._tool_metadata(session_id)),
            recent_messages=[{"role": item.role, "content": item.content} for item in recent],
        )
        snapshot: TurnPayload = {
            "run_id": result.run.run_id,
            "trace_id": result.run.trace_id,
            "state": result.run.state.value,
            "termination_reason": result.run.termination_reason.value if result.run.termination_reason else None,
            "text": result.text,
            "confirmation": result.confirmation,
            "tool_results": [item.model_dump(mode="json") for item in result.tool_results],
            "events": result.events,
        }
        result.run.idempotency_key = idempotency_key
        result.run.response_payload = snapshot
        try:
            with self.uow_factory() as uow:
                uow.runs.create(result.run)
                now = utc_now()
                uow.messages.append(
                    MessageRecord(
                        message_id=str(uuid4()),
                        session_id=session_id,
                        role="user",
                        content=message,
                        run_id=result.run.run_id,
                        created_at=now,
                    )
                )
                if result.text:
                    uow.messages.append(
                        MessageRecord(
                            message_id=str(uuid4()),
                            session_id=session_id,
                            role="assistant",
                            content=result.text,
                            run_id=result.run.run_id,
                            created_at=utc_now(),
                        )
                    )
                if result.confirmation:
                    uow.confirmations.create(ConfirmationRecord(proposal=result.confirmation, created_at=now))
                uow.commit()
        except DuplicateIdempotencyKey as exc:
            # Another request committed the same key while this one ran.
            raise ApplicationError(
                "idempotency_conflict",
                "A run with this idempotency key already exists",
                trace_id=trace_id,
            ) from exc
        return snapshot

    def run_trace(self, run_id: str, *, trace_id: Optional[str] = None) -> RunTrace:
        """Read the redacted trace of a run."""
        with self.uow_factory() as uow:
            run = uow.runs.get(run_id)
        if not run:
            raise ApplicationError("not_found", "Run not found", trace_id=trace_id)
        return RunTrace(
            run_id=run.run_id,
            trace_id=run.trace_id,
            state=run.state.value,
            step_count=run.step_count,
            termination_reason=run.termination_reason.value if run.termination_reason else None,
            events=run.response_payload.get("events", []),
        )

    def run_events(self, run_id: str, *, trace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Read the stored events of a run.

        Runs stored before the event snapshot existed fall back to a
        synthetic start event, so a client always receives the stream
        header it expects.
        """
        with self.uow_factory() as uow:
            run = uow.runs.get(run_id)
        if not run:
            raise ApplicationError("not_found", "Run not found", trace_id=trace_id)
        events = run.response_payload.get("events")
        if events:
            return events
        return [{"event": "run_started", "run_id": run_id, "trace_id": run.trace_id}]

    def _tool_metadata(self, session_id: str) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {"world_id": session_id}
        if self.retriever is not None:
            metadata["retriever"] = self.retriever
        return metadata
