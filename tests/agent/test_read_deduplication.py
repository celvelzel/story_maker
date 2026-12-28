"""A read that asks the same question twice is answered once.

The runtime caches the result of a read-only tool call by its name and
arguments.  A call that can change the world is never answered from
the cache, and it clears the cache, because the world it read is no
longer the world.
"""
from pydantic import BaseModel

from src.agent.contracts import ModelResponse, ModelToolCall, ToolResult
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext, ToolDefinition
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway


class _EmptyArgs(BaseModel):
    pass


def _query(call_id: str, arguments: str = "{}") -> ModelToolCall:
    return ModelToolCall(id=call_id, name="query_world_state", arguments_raw=arguments)


def _run(responses, **budget):
    model = FakeAgentModel(responses)
    runtime = AgentRuntime(model, ToolRegistry(default_world_tools()), **budget)
    return model, runtime.run(
        session_id="s",
        user_input="look around",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )


def test_the_same_read_is_executed_once():
    _model, result = _run([
        ModelResponse(tool_calls=[_query("c1")]),
        ModelResponse(tool_calls=[_query("c2")]),
        ModelResponse(content="The hall is empty."),
    ])
    # Both calls are answered, but only the first one ran the tool.
    assert len(result.tool_results) == 2
    events = [event for event in result.events if event.get("event") == "tool_result"]
    assert [event.get("cached") for event in events] == [None, True]


def test_a_cached_read_still_answers_its_own_call():
    _model, result = _run([
        ModelResponse(tool_calls=[_query("c1")]),
        ModelResponse(tool_calls=[_query("c2")]),
        ModelResponse(content="The hall is empty."),
    ])
    # The protocol needs every tool message to name the call it answers.
    assert [item.tool_call_id for item in result.tool_results] == ["c1", "c2"]
    assert result.tool_results[0].data == result.tool_results[1].data


def test_a_different_read_is_not_answered_from_the_cache():
    _model, result = _run([
        ModelResponse(tool_calls=[_query("c1", '{"entity_name":"ada"}')]),
        ModelResponse(tool_calls=[_query("c2", '{"entity_name":"bob"}')]),
        ModelResponse(content="Neither is known."),
    ])
    events = [event for event in result.events if event.get("event") == "tool_result"]
    assert [event.get("cached") for event in events] == [None, None]


def test_the_arguments_are_compared_by_value_not_by_order():
    _model, result = _run([
        ModelResponse(tool_calls=[_query("c1", '{"entity_name":"ada","entity_type":"person"}')]),
        ModelResponse(tool_calls=[_query("c2", '{"entity_type":"person","entity_name":"ada"}')]),
        ModelResponse(content="Same question."),
    ])
    events = [event for event in result.events if event.get("event") == "tool_result"]
    assert events[1].get("cached") is True


def test_a_write_is_never_answered_from_the_cache():
    write = ModelToolCall(
        id="w1",
        name="update_world_state",
        arguments_raw='{"operation":"upsert_entity","name":"Ada","entity_type":"person","expected_world_version":0,"idempotency_key":"i1"}',
    )
    model = FakeAgentModel([
        ModelResponse(tool_calls=[write]),
        ModelResponse(tool_calls=[_query("c1")]),
    ])
    runtime = AgentRuntime(model, ToolRegistry(default_world_tools()))
    result = runtime.run(
        session_id="s",
        user_input="add ada",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    # The write stops the run for a confirmation, so the read never ran.
    assert result.confirmation is not None
    assert len(model.calls) == 1


def test_a_write_clears_the_cached_reads():
    """A write can change what a read would return, so the cache goes."""
    writes: list[str] = []

    def _marker(_args, _context):
        writes.append("marked")
        return ToolResult(tool_call_id="pending", name="record_marker", ok=True)

    registry = ToolRegistry(default_world_tools() + [
        ToolDefinition("record_marker", "records a marker", _EmptyArgs, _marker, risk_level="write"),
    ])
    marker = ModelToolCall(id="w1", name="record_marker", arguments_raw="{}")
    model = FakeAgentModel([
        ModelResponse(tool_calls=[_query("c1")]),
        ModelResponse(tool_calls=[marker]),
        ModelResponse(tool_calls=[_query("c2")]),
        ModelResponse(content="Done."),
    ])
    runtime = AgentRuntime(model, registry)
    result = runtime.run(
        session_id="s",
        user_input="look then add",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    events = [event for event in result.events if event.get("event") == "tool_result"]
    # The first read was cached, but the write in between means the
    # second read asks its question again.
    assert [event.get("cached") for event in events] == [None, None, None]
    assert writes == ["marked"]


def test_the_audit_records_that_a_call_was_answered_from_the_cache():
    model, result = _run([
        ModelResponse(tool_calls=[_query("c1")]),
        ModelResponse(tool_calls=[_query("c2")]),
        ModelResponse(content="The hall is empty."),
    ])
    assert len(result.tool_attempts) == 2
    assert result.tool_attempts[0].outcome.get("cached") is None
    assert result.tool_attempts[1].outcome.get("cached") is True
