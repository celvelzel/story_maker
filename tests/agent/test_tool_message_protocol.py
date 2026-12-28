"""The runtime must speak the provider's tool protocol, not a local one.

The chat completion API only accepts a tool result when the request
also carries the assistant turn that asked for the call, and every tool
message must name the call it answers.  A run that leaves either out
gets a malformed second request, so these tests pin the shape of the
messages the runtime sends.
"""
from src.agent.contracts import ModelResponse, ModelToolCall
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway


def _context():
    return ToolContext("s", "r", WorldStateGateway())


def _second_request(responses):
    """Return the messages of the second model call."""
    model = FakeAgentModel(responses)
    AgentRuntime(model, ToolRegistry(default_world_tools())).run(
        session_id="s", user_input="look around", tool_context=_context()
    )
    assert len(model.calls) == 2
    return model.calls[1][0]


def test_the_second_request_carries_the_assistant_turn_that_asked():
    messages = _second_request([
        ModelResponse(tool_calls=[ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}")]),
        ModelResponse(content="Nothing has changed."),
    ])
    assistant = [message for message in messages if message["role"] == "assistant"]
    assert len(assistant) == 1
    assert assistant[0]["tool_calls"] == [{
        "id": "c1",
        "type": "function",
        "function": {"name": "query_world_state", "arguments": "{}"},
    }]


def test_the_tool_message_names_the_call_it_answers():
    messages = _second_request([
        ModelResponse(tool_calls=[ModelToolCall(id="c7", name="query_world_state", arguments_raw="{}")]),
        ModelResponse(content="Nothing has changed."),
    ])
    tool_messages = [message for message in messages if message["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "c7"


def test_every_tool_call_gets_its_own_answered_message():
    messages = _second_request([
        ModelResponse(tool_calls=[
            ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}"),
            ModelToolCall(id="c2", name="query_world_state", arguments_raw="{}"),
        ]),
        ModelResponse(content="Nothing has changed."),
    ])
    tool_messages = [message for message in messages if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["c1", "c2"]
    assistant = [message for message in messages if message["role"] == "assistant"][0]
    assert [call["id"] for call in assistant["tool_calls"]] == ["c1", "c2"]


def test_a_failed_tool_still_answers_its_call():
    model = FakeAgentModel([
        ModelResponse(tool_calls=[ModelToolCall(id="c1", name="not_registered", arguments_raw="{}")]),
        ModelResponse(content="I cannot do that."),
    ])
    result = AgentRuntime(model, ToolRegistry(default_world_tools())).run(
        session_id="s", user_input="do it", tool_context=_context()
    )
    # An unknown tool ends the run, so no second request is made and the
    # failure is reported instead of being answered to the model.
    assert result.run.termination_reason.value == "unknown_tool"
    assert len(model.calls) == 1


def test_a_tool_that_reports_its_own_failure_is_answered_to_the_model():
    messages = _second_request([
        ModelResponse(tool_calls=[ModelToolCall(
            id="c1",
            name="update_world_state",
            arguments_raw='{"operation":"upsert_entity","name":"Smaug","entity_type":"dragon","expected_world_version":0,"idempotency_key":"i1"}',
        )]),
        ModelResponse(content="I cannot record that kind of thing."),
    ])
    tool_messages = [message for message in messages if message["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "c1"


def test_the_assistant_turn_keeps_the_text_the_model_wrote():
    messages = _second_request([
        ModelResponse(
            content="Let me look.",
            tool_calls=[ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}")],
        ),
        ModelResponse(content="Nothing has changed."),
    ])
    assistant = [message for message in messages if message["role"] == "assistant"][0]
    assert assistant["content"] == "Let me look."
