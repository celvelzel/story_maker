"""The run budget says how much of it was spent.

The runtime used to report "the maximum was exceeded" without saying
what the maximum was.  A run that ended on the budget could not be
diagnosed from its own error, so the error now carries the numbers.
"""
from src.agent.contracts import ModelResponse, ModelToolCall
from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway


def _runtime(responses, **budget):
    model = FakeAgentModel(responses)
    return model, AgentRuntime(model, ToolRegistry(default_world_tools()), **budget)


def test_the_step_budget_still_ends_a_run_that_never_answers():
    model, runtime = _runtime(
        [
            ModelResponse(tool_calls=[ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}")]),
            ModelResponse(tool_calls=[ModelToolCall(id="c2", name="query_world_state", arguments_raw="{}")]),
        ],
        max_steps=2,
        total_timeout_seconds=30,
    )
    result = runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.run.termination_reason.value == "max_steps"
    assert result.run.error.code == "max_steps"
    assert result.run.error.details["max_steps"] == 2
    assert result.run.error.details["steps"] == 2


def test_the_tool_budget_says_how_much_was_spent():
    _model, runtime = _runtime(
        [
            ModelResponse(tool_calls=[
                ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}"),
                ModelToolCall(id="c2", name="query_world_state", arguments_raw="{}"),
            ]),
        ],
        max_steps=4,
        max_tool_calls=1,
    )
    result = runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.run.termination_reason.value == "max_steps"
    assert result.run.error.details["tool_calls_used"] == 1
    assert result.run.error.details["max_tool_calls"] == 1


def test_the_defaults_stay_the_ones_the_runtime_always_used():
    model, runtime = _runtime([ModelResponse(content="done")])
    assert runtime.max_steps == 4
    assert runtime.max_tool_calls == 4
    assert runtime.total_timeout_seconds == 30.0
    result = runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.text == "done"
