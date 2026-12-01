"""Confirmation use case: approve, reject or expire a world-state proposal."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from src.agent.contracts import RunState, TerminationReason, utc_now
from src.persistence.ports import ConfirmationAlreadyActed, ConfirmationRecord, UnitOfWork

from .errors import ApplicationError
from .world import record_from_world, world_from_record


@dataclass(frozen=True)
class ConfirmationOutcome:
    """The public result of acting on a confirmation."""

    confirmation_id: str
    status: str
    world_version: Optional[int] = None


class ConfirmationService:
    """Decides the fate of a pending confirmation.

    The proposal, the world write, the run state and the session projection
    form one unit of work, so an approval either lands completely or not
    at all.
    """

    def __init__(self, *, uow_factory: Callable[[], UnitOfWork]):
        self.uow_factory = uow_factory

    def act(
        self,
        confirmation_id: str,
        *,
        approve: bool,
        trace_id: Optional[str] = None,
    ) -> ConfirmationOutcome:
        """Approve, reject or expire a confirmation exactly once."""
        with self.uow_factory() as uow:
            record = uow.confirmations.get(confirmation_id)
            if not record:
                raise ApplicationError("not_found", "Confirmation not found", trace_id=trace_id)
            if record.acted_at is not None or record.proposal.status != "pending":
                raise ApplicationError(
                    "confirmation_already_acted",
                    "Confirmation can only be acted once",
                    trace_id=trace_id,
                )
            now = utc_now()
            try:
                if now >= record.proposal.expires_at:
                    return self._close(uow, record, status="expired", reason=TerminationReason.CONFIRMATION_EXPIRED, now=now)
                if not approve:
                    return self._close(uow, record, status="rejected", reason=TerminationReason.CONFIRMATION_REJECTED, now=now)
                return self._approve(uow, record, now=now, trace_id=trace_id)
            except ConfirmationAlreadyActed as exc:
                # A concurrent approval or rejection won the race; the
                # repository decides which one, the loser is told so.
                raise ApplicationError(
                    "confirmation_already_acted",
                    "Confirmation can only be acted once",
                    trace_id=trace_id,
                ) from exc

    def _close(
        self,
        uow: UnitOfWork,
        record: ConfirmationRecord,
        *,
        status: str,
        reason: TerminationReason,
        now: datetime,
    ) -> ConfirmationOutcome:
        """Fail the run without touching the world."""
        uow.confirmations.act_once(record.proposal.confirmation_id, status=status, acted_at=now)
        run = uow.runs.get(record.proposal.run_id)
        if run:
            run.state = RunState.FAILED
            run.termination_reason = reason
            uow.runs.update(run)
        uow.commit()
        return ConfirmationOutcome(confirmation_id=record.proposal.confirmation_id, status=status)

    def _approve(
        self,
        uow: UnitOfWork,
        record: ConfirmationRecord,
        *,
        now: datetime,
        trace_id: Optional[str],
    ) -> ConfirmationOutcome:
        """Apply the proposal to the world and project the new version."""
        proposal = record.proposal
        if not proposal.digest_matches():
            raise ApplicationError(
                "confirmation_tampered",
                "Confirmation proposal hash does not match",
                trace_id=trace_id,
            )
        world_record = uow.worlds.get(proposal.session_id)
        if world_record is None:
            raise ApplicationError("not_found", "Session world state not found", trace_id=trace_id)
        world = world_from_record(world_record)
        arguments = dict(proposal.canonical_arguments)
        expected_version = proposal.expected_world_version
        arguments.pop("expected_world_version", None)
        arguments.pop("idempotency_key", None)
        try:
            world.apply_operations([arguments], expected_version=expected_version)
            uow.worlds.save(record_from_world(proposal.session_id, world), expected_version=expected_version)
        except ValueError as exc:
            raise ApplicationError("world_version_conflict", str(exc), trace_id=trace_id) from exc
        uow.confirmations.act_once(proposal.confirmation_id, status="approved", acted_at=now)
        run = uow.runs.get(proposal.run_id)
        if run:
            run.state = RunState.COMPLETED
            uow.runs.update(run)
        session = uow.sessions.get(proposal.session_id)
        if session:
            uow.sessions.save(session.model_copy(update={"world_version": world.version, "updated_at": now}))
        uow.commit()
        return ConfirmationOutcome(
            confirmation_id=proposal.confirmation_id,
            status="approved",
            world_version=world.version,
        )
