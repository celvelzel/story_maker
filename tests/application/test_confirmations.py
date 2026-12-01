"""Use-case tests for the confirmation lifecycle."""
from __future__ import annotations

from datetime import timedelta

import pytest

from src.agent.contracts import ConfirmationProposal, RunState, proposal_digest, utc_now
from src.application import ApplicationError


def _proposal(session_id: str, *, expected_world_version: int = 0, expires_at=None, arguments=None) -> ConfirmationProposal:
    canonical = arguments if arguments is not None else {
        "operation": "upsert_entity",
        "name": "Ada",
        "entity_type": "person",
        "expected_world_version": expected_world_version,
        "idempotency_key": "write-1",
    }
    return ConfirmationProposal(
        confirmation_id="c1",
        run_id="r1",
        session_id=session_id,
        tool_call_id="pending",
        tool_name="update_world_state",
        canonical_arguments=canonical,
        proposal_hash=proposal_digest(canonical),
        expected_world_version=expected_world_version,
        idempotency_key="write-1",
        expires_at=expires_at or utc_now() + timedelta(minutes=10),
    )


def test_approval_applies_the_world_change_and_updates_the_session_projection(make_platform):
    platform = make_platform()
    session = platform.sessions.create_session(genre="fantasy")
    proposal = _proposal(session.session_id)
    platform.store_pending_confirmation(proposal)

    outcome = platform.confirmations.act(proposal.confirmation_id, approve=True)

    assert outcome.status == "approved"
    assert outcome.world_version == 1
    with platform.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        run = uow.runs.get(proposal.run_id)
        stored = uow.confirmations.get(proposal.confirmation_id)
        summary = uow.sessions.get(session.session_id)
    assert world.version == 1
    assert [node["key"] for node in world.snapshot["nodes"]] == ["ada"]
    assert run.state == RunState.COMPLETED
    assert stored.proposal.status == "approved"
    assert stored.acted_at is not None
    assert summary.world_version == 1


def test_rejection_fails_the_run_without_touching_the_world(make_platform):
    platform = make_platform()
    session = platform.sessions.create_session(genre="fantasy")
    proposal = _proposal(session.session_id)
    platform.store_pending_confirmation(proposal)

    outcome = platform.confirmations.act(proposal.confirmation_id, approve=False)

    assert outcome.status == "rejected"
    assert outcome.world_version is None
    with platform.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        run = uow.runs.get(proposal.run_id)
    assert world.version == 0
    assert run.state == RunState.FAILED
    assert run.termination_reason.value == "confirmation_rejected"


def test_a_proposal_past_its_deadline_is_closed_as_expired(make_platform):
    platform = make_platform()
    session = platform.sessions.create_session(genre="fantasy")
    proposal = _proposal(session.session_id, expires_at=utc_now() - timedelta(minutes=1))
    platform.store_pending_confirmation(proposal)

    outcome = platform.confirmations.act(proposal.confirmation_id, approve=True)

    assert outcome.status == "expired"
    assert outcome.world_version is None
    with platform.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        run = uow.runs.get(proposal.run_id)
    assert world.version == 0
    assert run.termination_reason.value == "confirmation_expired"


def test_a_confirmation_can_only_be_acted_once(make_platform):
    platform = make_platform()
    session = platform.sessions.create_session(genre="fantasy")
    proposal = _proposal(session.session_id)
    platform.store_pending_confirmation(proposal)
    platform.confirmations.act(proposal.confirmation_id, approve=False)

    with pytest.raises(ApplicationError) as excinfo:
        platform.confirmations.act(proposal.confirmation_id, approve=True)

    assert excinfo.value.code == "confirmation_already_acted"


def test_a_tampered_proposal_is_refused_and_the_world_is_untouched(make_platform):
    platform = make_platform()
    session = platform.sessions.create_session(genre="fantasy")
    proposal = _proposal(session.session_id)
    tampered = proposal.model_copy(
        update={"canonical_arguments": {**proposal.canonical_arguments, "name": "Eve"}}
    )
    platform.store_pending_confirmation(tampered)

    with pytest.raises(ApplicationError) as excinfo:
        platform.confirmations.act(tampered.confirmation_id, approve=True)

    assert excinfo.value.code == "confirmation_tampered"
    with platform.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
        stored = uow.confirmations.get(tampered.confirmation_id)
    assert world.version == 0
    assert stored.proposal.status == "pending"


def test_a_stale_world_version_is_refused(make_platform):
    platform = make_platform()
    session = platform.sessions.create_session(genre="fantasy")
    proposal = _proposal(session.session_id, expected_world_version=7)
    platform.store_pending_confirmation(proposal)

    with pytest.raises(ApplicationError) as excinfo:
        platform.confirmations.act(proposal.confirmation_id, approve=True)

    assert excinfo.value.code == "world_version_conflict"
    with platform.uow_factory() as uow:
        world = uow.worlds.get(session.session_id)
    assert world.version == 0


def test_an_unknown_confirmation_is_refused(make_platform):
    platform = make_platform()

    with pytest.raises(ApplicationError) as excinfo:
        platform.confirmations.act("missing", approve=True, trace_id="trace-1")

    assert excinfo.value.code == "not_found"
    assert excinfo.value.trace_id == "trace-1"
