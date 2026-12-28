"""Session and turn use cases.

A turn spans three transactions on purpose: the read transaction closes
before the Agent runs, so a slow model call never holds a database
connection; the idempotency key is reserved in a transaction of its own,
so a duplicate request finds the reservation instead of paying for a
second model call; and the run, its messages and its proposal are written
in one commit afterwards.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, NotRequired, Optional, TypedDict, cast
from uuid import uuid4

from src.agent.contracts import AgentErrorObject, AgentRun, RunState, utc_now
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import LoreSearch, ToolContext
from src.engine.world_state_service import WorldStateGateway
from src.persistence.ports import ConfirmationRecord, DuplicateIdempotencyKey, MessageRecord, SessionRecord, UnitOfWork

from .audit import audit_records
from .errors import ApplicationError, TurnInProgress
from .world import record_from_world, world_from_record

RECENT_MESSAGE_LIMIT = 6

#: How long a reservation stays valid before its outcome counts as unknown.
#: The Agent runtime finishes a turn well inside this window, so a
#: reservation that is older than this belongs to an attempt that died.
DEFAULT_RESERVATION_LEASE_SECONDS = 120.0

logger = logging.getLogger(__name__)


def turn_fingerprint(message: str) -> str:
    """Return the digest that binds an idempotency key to its content.

    The same key must carry the same content.  A different content is a
    client mistake and is refused instead of being replayed, so the digest
    is stored with the run.
    """
    canonical = json.dumps({"message": message}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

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
class TurnReservation:
    """The claim one request holds on an idempotency key.

    ``replay`` is set when the key was already answered; the caller
    returns that stored result instead of running the Agent again.
    """

    run_id: str
    attempt_id: str
    started_at: datetime
    replay: Optional[TurnPayload] = None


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
        retriever: LoreSearch | None = None,
        reservation_lease_seconds: float = DEFAULT_RESERVATION_LEASE_SECONDS,
    ):
        self.uow_factory = uow_factory
        self.runtime_factory = runtime_factory
        self.retriever = retriever
        self.reservation_lease_seconds = reservation_lease_seconds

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
        outside of it.  The idempotency key is reserved before the model
        call, so a duplicate request never starts a second one.  The run,
        the messages of the turn and the proposal are written together
        afterwards.
        """
        fingerprint = turn_fingerprint(message)
        with self.uow_factory() as uow:
            session = uow.sessions.get(session_id)
            world_record = uow.worlds.get(session_id)
            existing = uow.runs.find_by_idempotency(session_id, idempotency_key) if idempotency_key else None
            recent = uow.messages.recent(session_id, RECENT_MESSAGE_LIMIT) if session else []
        if not session or not world_record:
            raise ApplicationError("not_found", "Session not found", trace_id=trace_id)

        reservation = self._reserve(
            session_id=session_id,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
            trace_id=trace_id,
            existing=existing,
        )
        if reservation.replay is not None:
            return reservation.replay

        world = world_from_record(world_record)
        result = self.runtime_factory().run(
            session_id=session_id,
            user_input=message,
            tool_context=ToolContext(session_id, reservation.run_id, world, trace_id, world_id=session_id, retriever=self.retriever),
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
        result.run.request_fingerprint = fingerprint
        result.run.attempt_id = reservation.attempt_id
        result.run.started_at = reservation.started_at
        result.run.response_payload = snapshot
        try:
            with self.uow_factory() as uow:
                stored = uow.runs.get(reservation.run_id)
                if stored is None or stored.attempt_id != reservation.attempt_id:
                    # Another attempt took the request over while this one
                    # was running; its result must not be overwritten.
                    raise ApplicationError(
                        "idempotency_conflict",
                        "The turn request was taken over by another attempt",
                        trace_id=trace_id,
                    )
                uow.runs.update(result.run)
                now = utc_now()
                uow.messages.append(
                    MessageRecord(
                        message_id=str(uuid4()),
                        session_id=session_id,
                        role="user",
                        content=message,
                        run_id=reservation.run_id,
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
                            run_id=reservation.run_id,
                            created_at=utc_now(),
                        )
                    )
                if result.confirmation:
                    uow.confirmations.create(ConfirmationRecord(proposal=result.confirmation, created_at=now))
                for record in audit_records(reservation.run_id, result.tool_attempts):
                    uow.runs.record_tool_call(record)
                uow.commit()
        except Exception:
            # The attempt is over and its outcome is known: it failed.
            # A later request with the same key may run it again.
            self._release(reservation, trace_id=trace_id)
            raise
        return snapshot

    def _reserve(
        self,
        *,
        session_id: str,
        idempotency_key: Optional[str],
        fingerprint: str,
        trace_id: str,
        existing: Optional[AgentRun],
    ) -> TurnReservation:
        """Claim the idempotency key of one turn.

        The claim is a row of its own, written before the model runs, so
        a duplicate request finds it and waits for it instead of paying
        for a second model call.
        """
        if existing is not None:
            replay = self._inspect(existing, fingerprint=fingerprint, trace_id=trace_id)
            if replay is not None:
                return TurnReservation(
                    run_id=existing.run_id,
                    attempt_id=existing.attempt_id or "",
                    started_at=existing.started_at,
                    replay=replay,
                )
            # The attempt failed and its outcome is known, so the client
            # may run it again under the same key.
            return self._take_over(
                existing=existing,
                fingerprint=fingerprint,
                trace_id=trace_id,
            )

        attempt_id = str(uuid4())
        run_id = str(uuid4())
        started_at = utc_now()
        try:
            with self.uow_factory() as uow:
                uow.runs.create(
                    AgentRun(
                        run_id=run_id,
                        session_id=session_id,
                        trace_id=trace_id,
                        state=RunState.RUNNING,
                        idempotency_key=idempotency_key,
                        request_fingerprint=fingerprint,
                        attempt_id=attempt_id,
                        started_at=started_at,
                    )
                )
                uow.commit()
        except DuplicateIdempotencyKey:
            # Another request claimed the key between the read and the
            # write; its claim decides what this request does.
            with self.uow_factory() as uow:
                claimed = uow.runs.find_by_idempotency(session_id, idempotency_key)
            if claimed is None:
                raise ApplicationError(
                    "idempotency_conflict",
                    "A run with this idempotency key already exists",
                    trace_id=trace_id,
                )
            return self._reserve(
                session_id=session_id,
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                trace_id=trace_id,
                existing=claimed,
            )
        return TurnReservation(run_id=run_id, attempt_id=attempt_id, started_at=started_at)

    def _inspect(
        self,
        existing: AgentRun,
        *,
        fingerprint: str,
        trace_id: str,
    ) -> Optional[TurnPayload]:
        """Return the stored answer of a finished attempt, if there is one.

        ``None`` means the attempt may be run again.  The other outcomes
        are raised, because the client has to know what happened.
        """
        if existing.request_fingerprint and existing.request_fingerprint != fingerprint:
            raise ApplicationError(
                "idempotency_conflict",
                "This idempotency key was already used for a different request",
                trace_id=trace_id,
            )
        if existing.state == RunState.RUNNING:
            if self._lease_expired(existing):
                # The attempt died and its outcome is unknown.  It is not
                # run again behind the client's back.
                raise ApplicationError(
                    "turn_outcome_unknown",
                    "The outcome of the previous attempt is unknown; start a new turn with a new idempotency key",
                    trace_id=trace_id,
                )
            raise TurnInProgress(run_id=existing.run_id, trace_id=trace_id)
        if existing.state in (RunState.COMPLETED, RunState.AWAITING_CONFIRMATION) and existing.response_payload:
            return cast(TurnPayload, existing.response_payload)
        return None

    def _take_over(
        self,
        *,
        existing: AgentRun,
        fingerprint: str,
        trace_id: str,
    ) -> TurnReservation:
        """Take a failed attempt over so the client can retry it."""
        attempt_id = str(uuid4())
        started_at = utc_now()
        with self.uow_factory() as uow:
            stored = uow.runs.get(existing.run_id)
            if stored is None:
                raise ApplicationError("not_found", "Run not found", trace_id=trace_id)
            uow.runs.update(
                stored.model_copy(
                    update={
                        "state": RunState.RUNNING,
                        "trace_id": trace_id,
                        "attempt_id": attempt_id,
                        "request_fingerprint": fingerprint,
                        "started_at": started_at,
                        "response_payload": {},
                        "error": None,
                        "termination_reason": None,
                        "step_count": 0,
                    }
                )
            )
            uow.commit()
        return TurnReservation(run_id=existing.run_id, attempt_id=attempt_id, started_at=started_at)

    def _release(self, reservation: TurnReservation, *, trace_id: str) -> None:
        """Record that an attempt ended without an answer.

        The next request with the same key may run it again, because the
        outcome of this attempt is known: it failed.
        """
        try:
            with self.uow_factory() as uow:
                stored = uow.runs.get(reservation.run_id)
                if stored is None or stored.attempt_id != reservation.attempt_id:
                    # The reservation belongs to another attempt now.
                    return
                uow.runs.update(
                    stored.model_copy(
                        update={
                            "state": RunState.FAILED,
                            "error": AgentErrorObject(
                                code="turn_interrupted",
                                stage="turn",
                                message="The turn did not finish",
                                retryable=True,
                            ),
                        }
                    )
                )
                uow.commit()
        except Exception as exc:  # pragma: no cover - the original error wins
            logger.error(
                "turn reservation could not be released: trace_id=%s run_id=%s reason=%s",
                trace_id,
                reservation.run_id,
                exc.__class__.__name__,
            )

    def _lease_expired(self, run: AgentRun) -> bool:
        """Return whether a reservation outlived its lease."""
        started_at = run.started_at
        if started_at.tzinfo is None:
            started_at = started_at.replace(tzinfo=utc_now().tzinfo)
        return (utc_now() - started_at).total_seconds() > self.reservation_lease_seconds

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
