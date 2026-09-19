import json
from datetime import datetime, timezone

import pytest

from src.agent.contracts import (
    AgentErrorObject,
    AgentRun,
    ConfirmationProposal,
    RunState,
    TerminationReason,
    ToolResult,
)


def test_agent_contracts_round_trip_as_json():
    run = AgentRun(run_id="run-1", session_id="session-1", trace_id="trace-1")
    restored = AgentRun.model_validate_json(run.model_dump_json())
    assert restored == run


def test_tool_failure_requires_safe_error_object():
    with pytest.raises(ValueError):
        ToolResult(tool_call_id="call-1", name="read", ok=False)

    result = ToolResult(
        tool_call_id="call-1",
        name="read",
        ok=False,
        error=AgentErrorObject(code="tool_error", stage="execute", message="failed"),
    )
    assert "traceback" not in result.model_dump_json().lower()


def test_enums_cover_frozen_states_and_termination_reasons():
    assert {item.value for item in RunState} == {
        "running", "awaiting_confirmation", "completed", "failed", "cancelled"
    }
    assert TerminationReason.MAX_STEPS.value == "max_steps"
    assert TerminationReason.CONFIRMATION_EXPIRED.value == "confirmation_expired"


def test_confirmation_proposal_is_explicit_and_serializable():
    proposal = ConfirmationProposal(
        confirmation_id="confirm-1",
        run_id="run-1",
        session_id="session-1",
        tool_call_id="call-1",
        tool_name="update_world_state",
        canonical_arguments={"operation": "set_entity_status"},
        proposal_hash="a" * 16,
        expected_world_version=3,
        idempotency_key="idem-1",
        expires_at=datetime.now(timezone.utc),
    )
    assert json.loads(proposal.model_dump_json())["expected_world_version"] == 3
