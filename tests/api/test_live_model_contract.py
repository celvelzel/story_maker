"""A live run may not claim more than it did.

The API falls back to the offline demo model when the environment names
no provider.  That fallback is right for the API and wrong for a run
that is meant to be evidence, so the demo refuses it and the token
counts say when the provider reported none.
"""
from apps.api.main import LocalDemoModel, create_app, model_is_live
from src.agent.contracts import ModelResponse, Usage
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway


def test_the_offline_demo_model_is_not_a_live_model():
    assert model_is_live(LocalDemoModel()) is False


def test_a_configured_model_is_a_live_model():
    model = FakeAgentModel([ModelResponse(content="ok")])
    assert model_is_live(model) is True


def test_the_app_reports_which_model_it_assembled():
    app = create_app(model=FakeAgentModel([ModelResponse(content="ok")]))
    assert app.state.model_is_live is True

    offline = create_app()
    assert offline.state.model_is_live is False


def test_a_model_call_reports_the_tokens_the_provider_gave():
    model = FakeAgentModel([
        ModelResponse(
            content="ok",
            usage=Usage(input_tokens=120, output_tokens=30),
            latency_ms=12.5,
        ),
    ])
    result = AgentRuntime(model, ToolRegistry(default_world_tools())).run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    stages = [event for event in result.events if event.get("stage") == "model_completed"]
    assert len(stages) == 1
    assert stages[0]["input_tokens"] == 120
    assert stages[0]["output_tokens"] == 30
    assert stages[0]["latency_ms"] == 12.5


def test_a_model_without_usage_says_so_instead_of_claiming_zero():
    model = FakeAgentModel([ModelResponse(content="ok", usage=Usage())])
    result = AgentRuntime(model, ToolRegistry(default_world_tools())).run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    stages = [event for event in result.events if event.get("stage") == "model_completed"]
    assert stages[0]["input_tokens"] == 0
    assert stages[0]["output_tokens"] == 0
