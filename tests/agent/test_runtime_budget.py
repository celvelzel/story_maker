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
    assert runtime.read_tool_budget == 4
    assert runtime.write_tool_budget == 1
    assert runtime.total_timeout_seconds == 30.0
    result = runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.text == "done"


def test_a_read_budget_of_its_own_ends_the_run_with_its_own_reason():
    """The read quota is spent before the turn runs out of steps."""
    _model, runtime = _runtime(
        [
            ModelResponse(tool_calls=[ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}")]),
            ModelResponse(tool_calls=[ModelToolCall(id="c2", name="query_world_state", arguments_raw="{}")]),
        ],
        max_steps=4,
        read_tool_budget=1,
    )
    result = runtime.run(
        session_id="s",
        user_input="look",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.run.termination_reason.value == "tool_budget_exhausted"
    assert result.run.error.code == "tool_budget_exhausted"
    assert result.run.error.details["risk_level"] == "read"
    assert result.run.error.details["budget"] == 1
    assert result.run.error.details["spent"] == 1
    # The call that was refused never reached the tool.
    assert len(result.tool_results) == 1


def test_the_read_budget_does_not_touch_the_write_budget():
    """The two quotas are counted apart from each other."""
    _model, runtime = _runtime(
        [
            ModelResponse(tool_calls=[ModelToolCall(id="c1", name="query_world_state", arguments_raw="{}")]),
            ModelResponse(tool_calls=[ModelToolCall(
                id="w1",
                name="update_world_state",
                arguments_raw=(
                    '{"operation":"upsert_entity","name":"Ada","entity_type":"person",'
                    '"expected_world_version":0,"idempotency_key":"k1"}'
                ),
            )]),
        ],
        max_steps=4,
        read_tool_budget=1,
    )
    result = runtime.run(
        session_id="s",
        user_input="look then write",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.confirmation is not None
    assert result.run.termination_reason is None


def test_a_write_budget_of_zero_turns_the_agent_into_a_reader():
    """A deployment may run an Agent that may not touch the world."""
    _model, runtime = _runtime(
        [
            ModelResponse(tool_calls=[ModelToolCall(
                id="w1",
                name="update_world_state",
                arguments_raw=(
                    '{"operation":"upsert_entity","name":"Ada","entity_type":"person",'
                    '"expected_world_version":0,"idempotency_key":"k1"}'
                ),
            )]),
        ],
        max_steps=4,
        write_tool_budget=0,
    )
    result = runtime.run(
        session_id="s",
        user_input="write",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.run.termination_reason.value == "tool_budget_exhausted"
    assert result.run.error.details["risk_level"] == "write"
    assert result.confirmation is None
    assert result.tool_results == []


def test_a_write_that_changed_nothing_costs_no_write_budget():
    """A refused write costs the world nothing, so it costs no budget."""
    _model, runtime = _runtime(
        [
            ModelResponse(tool_calls=[ModelToolCall(
                id="w1",
                name="update_world_state",
                arguments_raw=(
                    '{"operation":"upsert_entity","name":"Smaug","entity_type":"dragon",'
                    '"expected_world_version":0,"idempotency_key":"k1"}'
                ),
            )]),
            ModelResponse(content="That kind of thing does not belong here."),
        ],
        max_steps=4,
        write_tool_budget=1,
    )
    result = runtime.run(
        session_id="s",
        user_input="write",
        tool_context=ToolContext("s", "r", WorldStateGateway()),
    )
    assert result.text is not None
    assert result.confirmation is None
