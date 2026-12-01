"""A tool that runs past its deadline cannot change anything afterwards.

The runtime gives up on a slow tool and keeps running the thread in the
background.  The result that arrives late is discarded, so a tool that
misbehaves cannot change the world after the run has already failed.
"""
from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict

from src.agent.contracts import ModelResponse, ModelToolCall, TerminationReason
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext, ToolDefinition
from src.agent.tools.registry import ToolRegistry
from src.engine.world_state_service import WorldStateGateway


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _slow_write_tool(gateway: WorldStateGateway, delay: float) -> ToolDefinition:
    """Return a tool that writes to the world long after its deadline."""

    def _handler(args: _NoArgs, context: ToolContext):
        time.sleep(delay)
        gateway.apply_operations(
            [{"operation": "upsert_entity", "name": "Ada", "entity_type": "person"}],
            expected_version=0,
        )
        return {"written": True}

    return ToolDefinition("slow_write", "A tool that writes too late.", _NoArgs, _handler, timeout_seconds=0.05)


def _runtime(gateway: WorldStateGateway) -> AgentRuntime:
    registry = ToolRegistry([_slow_write_tool(gateway, 0.4)])
    model = FakeAgentModel([ModelResponse(tool_calls=[ModelToolCall(id="c1", name="slow_write", arguments_raw="{}")])])
    return AgentRuntime(model, registry)


def test_a_tool_that_overruns_its_deadline_fails_the_run():
    gateway = WorldStateGateway()

    result = _runtime(gateway).run(session_id="s", user_input="go", tool_context=ToolContext("s", "r", gateway))

    assert result.run.termination_reason == TerminationReason.TOOL_TIMEOUT
    assert result.tool_results == []
    assert result.run.error.code == "tool_timeout"


def test_a_late_tool_result_is_not_committed():
    gateway = WorldStateGateway()

    result = _runtime(gateway).run(session_id="s", user_input="go", tool_context=ToolContext("s", "r", gateway))

    # The runtime returned already; the world is still the one it started with.
    assert gateway.version == 0
    assert gateway.entity_count == 0
    assert not [event for event in result.events if event.get("event") == "tool_completed"]

