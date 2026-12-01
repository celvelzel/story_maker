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
    proposal_digest,
)

# Digests produced by the original implementation. They pin the persisted
# proposal format: changing the serialisation would invalidate every stored
# confirmation, so the values are fixed here instead of being recomputed.
GOLDEN_PROPOSAL_DIGESTS = {
    "upsert_entity": (
        {
            "operation": "upsert_entity",
            "name": "Ada",
            "entity_type": "person",
            "description": "",
            "status": {},
            "context": "",
            "confidence": 1.0,
            "expected_world_version": 0,
            "idempotency_key": "i1",
        },
        "dcff4b68a114fc800928338edbe582c56fa10f38d8a8bd52936b7d67d43e2857",
    ),
    "upsert_entity_unicode": (
        {
            "operation": "upsert_entity",
            "name": "艾达",
            "entity_type": "person",
            "description": "魔法师",
            "status": {"alive": "是"},
            "context": "",
            "confidence": 1.0,
            "expected_world_version": 3,
            "idempotency_key": "写-1",
        },
        "0240d50ed0bf5bf54fcb3689a2186c44f053619b8d09d4702db0502b084c989c",
    ),
    "upsert_relation": (
        {
            "operation": "upsert_relation",
            "source": "Alice",
            "target": "Bob",
            "relation": "knows",
            "description": "",
            "status": {},
            "context": "friends",
            "confidence": 0.75,
            "expected_world_version": 7,
            "idempotency_key": "rel-9",
        },
        "6ef3d0a84ac5415211d4a84c398e563ed4821f0edee6c46e6b7b61ec3363dda3",
    ),
}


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


@pytest.mark.parametrize("label", sorted(GOLDEN_PROPOSAL_DIGESTS))
def test_proposal_digest_keeps_the_persisted_format(label):
    arguments, expected = GOLDEN_PROPOSAL_DIGESTS[label]

    assert proposal_digest(arguments) == expected


def test_proposal_digest_ignores_key_order():
    arguments = {"operation": "upsert_entity", "name": "Ada", "entity_type": "person"}
    reordered = {"entity_type": "person", "name": "Ada", "operation": "upsert_entity"}

    assert proposal_digest(arguments) == proposal_digest(reordered)


def test_confirmation_proposal_detects_tampered_arguments():
    arguments = {"operation": "upsert_entity", "name": "Ada"}
    proposal = ConfirmationProposal(
        confirmation_id="confirm-1",
        run_id="run-1",
        session_id="session-1",
        tool_call_id="call-1",
        tool_name="update_world_state",
        canonical_arguments=arguments,
        proposal_hash=proposal_digest(arguments),
        expected_world_version=0,
        idempotency_key="idem-1",
        expires_at=datetime.now(timezone.utc),
    )

    assert proposal.digest_matches()

    proposal.canonical_arguments = {"operation": "upsert_entity", "name": "Eve"}

    assert not proposal.digest_matches()
