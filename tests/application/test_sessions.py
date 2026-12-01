"""Use-case tests for the session and turn lifecycle."""
from __future__ import annotations

import pytest

from src.agent.contracts import AgentRun, ModelResponse, ModelToolCall
from src.application import ApplicationError


def test_create_session_persists_the_session_and_an_empty_world(make_platform):
    platform = make_platform()

    session = platform.sessions.create_session(genre="fantasy", user_id="u1")

    with platform.uow_factory() as uow:
        stored = uow.sessions.get(session.session_id)
        world = uow.worlds.get(session.session_id)
    assert stored is not None
    assert stored.genre == "fantasy"
    assert stored.user_id == "u1"
    assert world is not None
    assert world.version == 0
    assert world.snapshot["nodes"] == []
    assert session.world_version == 0


def test_get_session_reports_the_committed_world_version(make_platform):
    platform = make_platform()
    session = platform.sessions.create_session(genre="fantasy")

    summary = platform.sessions.get_session(session.session_id)

    assert summary.session_id == session.session_id
    assert summary.genre == "fantasy"
    assert summary.world_version == 0


def test_get_unknown_session_is_refused(make_platform):
    platform = make_platform()

    with pytest.raises(ApplicationError) as excinfo:
        platform.sessions.get_session("missing", trace_id="trace-1")

    assert excinfo.value.code == "not_found"
    assert excinfo.value.trace_id == "trace-1"


def test_submit_turn_runs_the_model_outside_the_read_transaction(make_platform):
    platform = make_platform([ModelResponse(content="hello")])
    session = platform.sessions.create_session(genre="fantasy")

    outcome = platform.sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="trace-1",
    )

    assert outcome["state"] == "completed"
    assert outcome["text"] == "hello"
    assert outcome["trace_id"] == "trace-1"
    assert platform.model.open_transactions_per_call == [0]


def test_submit_turn_persists_the_run_the_messages_and_the_events(make_platform):
    platform = make_platform([ModelResponse(content="hello")])
    session = platform.sessions.create_session(genre="fantasy")

    outcome = platform.sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="trace-1",
    )

    with platform.uow_factory() as uow:
        run = uow.runs.get(outcome["run_id"])
        messages = uow.messages.recent(session.session_id, 10)
    assert run is not None
    assert run.response_payload == outcome
    assert run.response_payload["events"]
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "hi"
    assert messages[1].content == "hello"


def test_submit_turn_replays_the_stored_snapshot_for_the_same_idempotency_key(make_platform):
    platform = make_platform([ModelResponse(content="hello")])
    session = platform.sessions.create_session(genre="fantasy")

    first = platform.sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="trace-1",
        idempotency_key="turn-1",
    )
    second = platform.sessions.submit_turn(
        session_id=session.session_id,
        message="hi",
        trace_id="trace-2",
        idempotency_key="turn-1",
    )

    assert second == first
    assert len(platform.model.open_transactions_per_call) == 1


def test_submit_turn_for_an_unknown_session_is_refused(make_platform):
    platform = make_platform([ModelResponse(content="hello")])

    with pytest.raises(ApplicationError) as excinfo:
        platform.sessions.submit_turn(session_id="missing", message="hi", trace_id="trace-1")

    assert excinfo.value.code == "not_found"
    assert platform.model.open_transactions_per_call == []


def test_a_turn_that_needs_confirmation_stores_the_proposal(make_platform):
    tool_call = ModelToolCall(
        id="c1",
        name="update_world_state",
        arguments_raw=(
            '{"operation":"upsert_entity","name":"Ada","entity_type":"person",'
            '"expected_world_version":0,"idempotency_key":"write-1"}'
        ),
    )
    platform = make_platform([ModelResponse(tool_calls=[tool_call])])
    session = platform.sessions.create_session(genre="fantasy")

    outcome = platform.sessions.submit_turn(
        session_id=session.session_id,
        message="add Ada",
        trace_id="trace-1",
    )

    assert outcome["state"] == "awaiting_confirmation"
    assert outcome["confirmation"]["session_id"] == session.session_id
    with platform.uow_factory() as uow:
        stored = uow.confirmations.get(outcome["confirmation"]["confirmation_id"])
    assert stored is not None
    assert stored.proposal.digest_matches()


def test_run_events_fall_back_to_a_start_event_for_runs_without_events(make_platform):
    platform = make_platform()
    with platform.uow_factory() as uow:
        uow.runs.create(AgentRun(run_id="r-old", session_id="s1", trace_id="trace-1"))
        uow.commit()

    events = platform.sessions.run_events("r-old")

    assert events == [{"event": "run_started", "run_id": "r-old", "trace_id": "trace-1"}]
