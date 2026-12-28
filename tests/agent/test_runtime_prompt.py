"""The runtime prompt describes the behaviour, not the permissions.

The prompt may tell the model when to stop asking and that a write
waits for a person.  It may not decide what the model is allowed to
write, and it may not describe a tool that does not exist.
"""
from apps.api.main import create_app, read_runtime_prompt_enabled
from src.agent.contracts import ModelResponse
from src.agent.model import FakeAgentModel
from src.agent.prompt import RUNTIME_PROMPT_VERSION, build_runtime_prompt, describe_tools
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway


def _schemas():
    return ToolRegistry(default_world_tools()).schemas()


def test_the_prompt_names_every_tool_the_run_has():
    prompt = build_runtime_prompt(_schemas(), max_steps=4)
    for schema in _schemas():
        name = schema["function"]["name"]
        assert name in prompt


def test_the_prompt_cannot_describe_a_tool_the_run_does_not_have():
    prompt = build_runtime_prompt(_schemas(), max_steps=4)
    assert "search_world_lore" not in prompt


def test_the_tool_list_comes_from_the_registry():
    registry = ToolRegistry(default_world_tools())
    described = describe_tools(registry.schemas())
    assert "query_world_state" in described
    assert "update_world_state" in described


def test_a_run_without_tools_still_gets_a_prompt():
    prompt = build_runtime_prompt([], max_steps=4)
    assert "no tools" in prompt


def test_the_prompt_states_the_step_budget():
    prompt = build_runtime_prompt(_schemas(), max_steps=7)
    assert "7 model calls" in prompt


def test_the_prompt_carries_no_credential():
    prompt = build_runtime_prompt(_schemas(), max_steps=4)
    lowered = prompt.lower()
    for word in ("api_key", "api key", "authorization", "bearer", "password", "secret"):
        assert word not in lowered


def test_the_prompt_says_that_a_write_waits_for_a_person():
    prompt = build_runtime_prompt(_schemas(), max_steps=4)
    assert "confirms" in prompt


def test_the_prompt_is_not_given_by_default(monkeypatch):
    monkeypatch.delenv("AGENT_RUNTIME_PROMPT", raising=False)
    assert read_runtime_prompt_enabled() is False
    app = create_app(model=FakeAgentModel([ModelResponse(content="ok")]))
    assert app.state.runtime_factory().system_prompt is None


def test_the_prompt_can_be_turned_on(monkeypatch):
    monkeypatch.setenv("AGENT_RUNTIME_PROMPT", "on")
    assert read_runtime_prompt_enabled() is True
    app = create_app(model=FakeAgentModel([ModelResponse(content="ok")]))
    runtime = app.state.runtime_factory()
    assert runtime.system_prompt is not None
    assert runtime.prompt_version == RUNTIME_PROMPT_VERSION


def test_the_run_records_which_prompt_version_it_used():
    model = FakeAgentModel([ModelResponse(content="ok")])
    runtime = AgentRuntime(
        model,
        ToolRegistry(default_world_tools()),
        system_prompt="behave",
        prompt_version=RUNTIME_PROMPT_VERSION,
    )
    result = runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.run.prompt_version == RUNTIME_PROMPT_VERSION


def test_the_prompt_is_the_first_message_of_the_run():
    model = FakeAgentModel([ModelResponse(content="ok")])
    runtime = AgentRuntime(
        model,
        ToolRegistry(default_world_tools()),
        system_prompt="behave",
        prompt_version=RUNTIME_PROMPT_VERSION,
    )
    runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    first_request = model.calls[0][0]
    assert first_request[0]["role"] == "system"
    assert first_request[0]["content"] == "behave"


def test_a_run_without_the_prompt_starts_with_the_history():
    model = FakeAgentModel([ModelResponse(content="ok")])
    runtime = AgentRuntime(model, ToolRegistry(default_world_tools()))
    runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
        recent_messages=[{"role": "user", "content": "earlier"}],
    )
    first_request = model.calls[0][0]
    assert first_request[0]["role"] == "user"
    assert first_request[0]["content"] == "earlier"
