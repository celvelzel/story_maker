from src.agent.contracts import ModelResponse, ModelToolCall, TerminationReason
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.agent.tools.base import ToolDefinition
from pydantic import BaseModel
import time
from src.engine.world_state_service import WorldStateGateway


def _runtime(responses):
    return AgentRuntime(FakeAgentModel(responses), ToolRegistry(default_world_tools()))


def test_runtime_direct_answer_has_explicit_termination():
    result = _runtime([ModelResponse(content="The gate opens.")]).run(session_id="s", user_input="open it", tool_context=ToolContext("s", "r", WorldStateGateway()))
    assert result.text == "The gate opens."
    assert result.run.termination_reason == TerminationReason.FINAL_ANSWER


def test_runtime_executes_read_tool_then_continues():
    result = _runtime([
        ModelResponse(tool_calls=[ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}")]),
        ModelResponse(content="Nothing has changed."),
    ]).run(session_id="s", user_input="look", tool_context=ToolContext("s", "r", WorldStateGateway()))
    assert result.text == "Nothing has changed."
    assert result.tool_results[0].ok


def test_runtime_write_tool_pauses_before_any_world_write():
    result = _runtime([ModelResponse(tool_calls=[ModelToolCall(id="c1", name="update_world_state", arguments_raw='{"operation":"upsert_entity","name":"Ada","entity_type":"person","expected_world_version":0,"idempotency_key":"i1"}')])]).run(session_id="s", user_input="add Ada", tool_context=ToolContext("s", "r", WorldStateGateway()))
    assert result.confirmation and result.run.state.value == "awaiting_confirmation"
    assert result.run.termination_reason is None


def test_runtime_unknown_tool_is_not_retried():
    result = _runtime([ModelResponse(tool_calls=[ModelToolCall(id="c1", name="not_registered", arguments_raw="{}")])]).run(session_id="s", user_input="do it", tool_context=ToolContext("s", "r", WorldStateGateway()))
    assert result.run.termination_reason == TerminationReason.UNKNOWN_TOOL


def test_runtime_enforces_actual_tool_call_budget_for_multi_call_response():
    model = FakeAgentModel([
        ModelResponse(tool_calls=[
            ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}"),
            ModelToolCall(id="c2", name="query_world_state", arguments_raw="{}"),
        ])
    ])
    runtime = AgentRuntime(model, ToolRegistry(default_world_tools()), max_steps=2, max_tool_calls=1)
    result = runtime.run(session_id="s", user_input="look", tool_context=ToolContext("s", "r", WorldStateGateway()))
    assert len(result.tool_results) == 1
    assert result.run.termination_reason == TerminationReason.MAX_STEPS
    assert any(event["event"] == "tool_result" for event in result.events)


class _EmptyArgs(BaseModel):
    pass


def test_runtime_maps_declared_tool_timeout():
    def slow_tool(_args, _context):
        time.sleep(0.05)
        from src.agent.contracts import ToolResult
        return ToolResult(tool_call_id="pending", name="slow", ok=True)

    registry = ToolRegistry([ToolDefinition("slow", "slow", _EmptyArgs, slow_tool, timeout_seconds=0.01)])
    model = FakeAgentModel([ModelResponse(tool_calls=[ModelToolCall(id="slow-1", name="slow", arguments_raw="{}")])])
    result = AgentRuntime(model, registry, total_timeout_seconds=1).run(
        session_id="s", user_input="wait", tool_context=ToolContext("s", "r", WorldStateGateway())
    )
    assert result.run.termination_reason == TerminationReason.TOOL_TIMEOUT
