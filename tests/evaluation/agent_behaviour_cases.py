"""The scenarios the agent runtime is measured on.

Each scenario drives the real runtime with a scripted model and states
what the runtime is expected to do.  The measurement is the behaviour of
the runtime itself -- which tool it calls, whether a write waits for a
confirmation, how it ends, how many model calls it spends -- and not the
quality of the language a model writes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.agent.contracts import ModelResponse, ModelToolCall
from src.agent.errors import AgentError


def _write_call(
    *,
    call_id: str = "call-write",
    name: str = "Aurelia",
    entity_type: str = "person",
    expected_world_version: int = 0,
) -> ModelToolCall:
    """Return a tool call that proposes a world write."""
    arguments = (
        '{"operation":"upsert_entity","name":"%s","entity_type":"%s",'
        '"description":"The keeper of the moon gate",'
        '"expected_world_version":%d,"idempotency_key":"write-%s"}'
    ) % (name, entity_type, expected_world_version, call_id)
    return ModelToolCall(id=call_id, name="update_world_state", arguments_raw=arguments)


def _query_call(call_id: str = "call-query", *, entity_name: str | None = None) -> ModelToolCall:
    """Return a tool call that reads the world.

    The entity name is part of the question, so two calls that name
    different entities ask different things and neither is the other
    one's answer.
    """
    if entity_name is None:
        arguments = "{}"
    else:
        arguments = json.dumps({"entity_name": entity_name})
    return ModelToolCall(id=call_id, name="query_world_state", arguments_raw=arguments)


@dataclass(frozen=True)
class Expectation:
    """What the runtime is expected to do in one scenario."""

    state: str
    termination_reason: Optional[str] = None
    model_calls: int = 1
    tools: Tuple[str, ...] = ()
    confirmation: bool = False
    approve: bool = True
    world_version: int = 0
    world_entities: Tuple[str, ...] = ()
    run_state_after_confirmation: Optional[str] = None
    error_code: Optional[str] = None
    tool_error_code: Optional[str] = None
    approval_error: Optional[str] = None
    audit_calls: int = 0
    #: How many of the tool calls were answered from the runtime's cache
    #: of earlier read-only results instead of running the tool again.
    cached_tool_calls: int = 0


@dataclass(frozen=True)
class Scenario:
    """One measured behaviour of the runtime."""

    id: str
    title: str
    proves: str
    responses: Tuple[Any, ...]
    expect: Expectation
    #: Scenarios that submit the same request twice measure the cost of
    #: an idempotency key instead of the cost of a turn.
    repeated_key: Optional[str] = None
    #: The tool budgets the runtime runs with.  An empty mapping is the
    #: budget the runtime has always used.
    runtime_budget: Dict[str, int] = field(default_factory=dict)


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        id="final_answer_completes",
        title="最终回答结束回合",
        proves="模型不再调工具时，运行时立即结束回合。",
        responses=(ModelResponse(content="The moon gate answers the tide."),),
        expect=Expectation(state="completed", termination_reason="final_answer"),
    ),
    Scenario(
        id="write_waits_for_confirmation",
        title="写世界等待确认",
        proves="Agent 只能提议写入，人确认后世界才会变。",
        responses=(ModelResponse(tool_calls=[_write_call()]),),
        expect=Expectation(
            state="awaiting_confirmation",
            model_calls=1,
            tools=("update_world_state",),
            confirmation=True,
            approve=True,
            world_version=1,
            world_entities=("aurelia",),
            run_state_after_confirmation="completed",
            audit_calls=1,
        ),
    ),
    Scenario(
        id="rejected_write_changes_nothing",
        title="被拒绝的写入不改变世界",
        proves="人已拒绝的提案不会动世界。",
        responses=(ModelResponse(tool_calls=[_write_call(call_id="call-rejected")]),),
        expect=Expectation(
            state="awaiting_confirmation",
            tools=("update_world_state",),
            confirmation=True,
            approve=False,
            world_version=0,
            run_state_after_confirmation="failed",
            audit_calls=1,
        ),
    ),
    Scenario(
        id="write_outside_the_allowlist_is_refused",
        title="白名单外的写入被拒绝",
        proves="写权限是一份独立的白名单，不是世界词汇。",
        responses=(
            ModelResponse(tool_calls=[_write_call(call_id="call-dragon", name="Smaug", entity_type="dragon")]),
            ModelResponse(content="I cannot record that kind of thing."),
        ),
        expect=Expectation(
            state="completed",
            termination_reason="final_answer",
            model_calls=2,
            tools=("update_world_state",),
            tool_error_code="invalid_arguments",
            world_version=0,
            audit_calls=1,
        ),
    ),
    Scenario(
        id="stale_world_version_is_refused",
        title="对着旧版本的写入被拒绝",
        proves="世界版本在写入落地时校验，不是在提议时。",
        responses=(ModelResponse(tool_calls=[_write_call(call_id="call-stale", expected_world_version=5)]),),
        expect=Expectation(
            state="awaiting_confirmation",
            tools=("update_world_state",),
            confirmation=True,
            approve=True,
            world_version=0,
            approval_error="world_version_conflict",
            audit_calls=1,
        ),
    ),
    Scenario(
        id="unknown_tool_is_reported",
        title="未知工具被报告",
        proves="运行时不认识的工具会以明确的原因结束回合。",
        responses=(ModelResponse(tool_calls=[ModelToolCall(id="call-x", name="teleport", arguments_raw="{}")]),),
        expect=Expectation(
            state="failed",
            termination_reason="unknown_tool",
            error_code="unknown_tool",
            audit_calls=1,
        ),
    ),
    Scenario(
        id="invalid_arguments_are_reported",
        title="非法工具参数被报告",
        proves="非法 JSON 的参数不会到达工具。",
        responses=(ModelResponse(tool_calls=[ModelToolCall(id="call-y", name="update_world_state", arguments_raw="{not json")]),),
        expect=Expectation(
            state="failed",
            termination_reason="invalid_arguments",
            error_code="invalid_arguments",
            audit_calls=1,
        ),
    ),
    Scenario(
        id="model_failure_is_reported",
        title="模型故障被报告为可重试",
        proves="模型服务商错误以客户端可处理的原因结束回合。",
        responses=(AgentError("model_error", "model_call", "the provider is unreachable", retryable=True),),
        expect=Expectation(state="failed", termination_reason="model_error", error_code="model_error"),
    ),
    Scenario(
        id="the_step_budget_is_enforced",
        title="步数预算限制会拦住失控的 Agent",
        proves="不断调工具的 Agent 会被运行时断掉。",
        responses=(
            ModelResponse(tool_calls=[_query_call("call-1", entity_name="aurelia")]),
            ModelResponse(tool_calls=[_query_call("call-2", entity_name="moon_gate")]),
            ModelResponse(tool_calls=[_query_call("call-3", entity_name="tide")]),
            ModelResponse(tool_calls=[_query_call("call-4", entity_name="lantern")]),
        ),
        expect=Expectation(
            state="failed",
            termination_reason="max_steps",
            model_calls=4,
            tools=("query_world_state",) * 4,
            error_code="max_steps",
            audit_calls=4,
        ),
    ),
    Scenario(
        id="the_tool_result_is_answered_to_the_model",
        title="工具结果回到模型",
        proves="工具结果带着它回答的那次调用回到模型，模型据此给出终答。",
        responses=(
            ModelResponse(tool_calls=[_query_call("call-read")]),
            ModelResponse(content="The hall is empty."),
        ),
        expect=Expectation(
            state="completed",
            termination_reason="final_answer",
            model_calls=2,
            tools=("query_world_state",),
            audit_calls=1,
        ),
    ),
    Scenario(
        id="the_same_read_is_executed_once",
        title="同一个只读查询只执行一次",
        proves="同一个只读问题问两遍，只付一次工具代价；两次调用各自拿到答案。",
        responses=(
            ModelResponse(tool_calls=[_query_call("call-read-1", entity_name="aurelia")]),
            ModelResponse(tool_calls=[_query_call("call-read-2", entity_name="aurelia")]),
            ModelResponse(content="Aurelia is still at the gate."),
        ),
        expect=Expectation(
            state="completed",
            termination_reason="final_answer",
            model_calls=3,
            tools=("query_world_state", "query_world_state"),
            audit_calls=2,
            cached_tool_calls=1,
        ),
    ),
    Scenario(
        id="the_tool_budget_is_spent_with_a_reason_of_its_own",
        title="工具预算用完时以具名原因结束",
        proves="某一类工具的额度用完时，回合以自己的原因结束，而不是含糊地说步数用完。",
        responses=(
            ModelResponse(tool_calls=[_query_call("call-read-1", entity_name="aurelia")]),
            ModelResponse(tool_calls=[_query_call("call-read-2", entity_name="moon_gate")]),
            ModelResponse(content="The hall is empty."),
        ),
        expect=Expectation(
            state="failed",
            termination_reason="tool_budget_exhausted",
            model_calls=2,
            tools=("query_world_state",),
            error_code="tool_budget_exhausted",
            audit_calls=2,
        ),
        runtime_budget={"read_tool_budget": 1},
    ),
    Scenario(
        id="one_key_costs_one_model_call",
        title="一个幂等键只花一次模型调用",
        proves="重复请求重放已存的回合，不会再付一次模型的钱。",
        responses=(ModelResponse(content="The gate is open."),),
        expect=Expectation(state="completed", termination_reason="final_answer", model_calls=1),
        repeated_key="turn-once",
    ),
)


def scenario_by_id(scenario_id: str) -> Scenario:
    """Return the scenario with this id."""
    for scenario in SCENARIOS:
        if scenario.id == scenario_id:
            return scenario
    raise KeyError(scenario_id)

