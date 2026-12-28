"""Run the agent behaviour scenarios and report what the runtime did.

The harness drives the real runtime with a scripted model, so the result
is deterministic and runs without a network.  It measures the behaviour
of the runtime -- which tool it calls, whether a write waits for a
confirmation, how the turn ends and how many model calls it spends.

    python -m tests.evaluation.agent_behaviour_runner
    python -m tests.evaluation.agent_behaviour_runner --out reports/agent_behaviour.md
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agent.model import FakeAgentModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.application import ApplicationError, ConfirmationService, SessionService
from src.persistence.repositories import InMemoryState, InMemoryUnitOfWork

from .agent_behaviour_cases import SCENARIOS, Expectation, Scenario


DEFAULT_REPORT_PATH = Path("docs/reports/evaluation/agent-runtime-evaluation.md")


@dataclass
class Observation:
    """What the runtime actually did in one scenario."""

    state: str
    termination_reason: Optional[str] = None
    model_calls: int = 0
    tools: Tuple[str, ...] = ()
    confirmation: bool = False
    world_version_before_confirmation: Optional[int] = None
    world_version: int = 0
    world_entities: Tuple[str, ...] = ()
    run_state_after_confirmation: Optional[str] = None
    error_code: Optional[str] = None
    tool_error_code: Optional[str] = None
    approval_error: Optional[str] = None
    audit_calls: int = 0
    replayed_same_run: Optional[bool] = None
    #: Whether the second request carries the assistant turn that asked
    #: for the tool and the identifier of the call it answers.
    tool_result_answered: Optional[bool] = None
    #: How many of the tool calls were answered from the runtime's cache
    #: of earlier read-only results.
    cached_tool_calls: int = 0


@dataclass
class Result:
    """One scenario with its observation and the differences to its expectation."""

    scenario_id: str
    title: str
    proves: str
    passed: bool
    differences: List[str] = field(default_factory=list)
    observation: Optional[Observation] = None


def _observe(scenario: Scenario) -> Observation:
    """Run one scenario and report what the runtime did."""
    model = FakeAgentModel(list(scenario.responses))
    state = InMemoryState()
    uow_factory = lambda: InMemoryUnitOfWork(state)
    sessions = SessionService(
        uow_factory=uow_factory,
        runtime_factory=lambda: AgentRuntime(
            model, ToolRegistry(default_world_tools()), **scenario.runtime_budget
        ),
    )
    confirmations = ConfirmationService(uow_factory=uow_factory)
    session = sessions.create_session(genre="fantasy")

    payload = sessions.submit_turn(
        session_id=session.session_id,
        message="the player acts",
        trace_id=f"trace-{scenario.id}",
        idempotency_key=scenario.repeated_key,
    )

    tool_results = payload.get("tool_results") or []
    tool_error_code = next(
        (result["error"]["code"] for result in tool_results if not result["ok"]),
        None,
    )
    confirmation = payload.get("confirmation")
    events = payload.get("events") or []
    cached_tool_calls = sum(
        1 for event in events if event.get("event") == "tool_result" and event.get("cached") is True
    )
    observation = Observation(
        state=payload["state"],
        termination_reason=payload.get("termination_reason"),
        model_calls=len(model.calls),
        tools=tuple(result["name"] for result in tool_results),
        confirmation=confirmation is not None,
        tool_error_code=tool_error_code,
        cached_tool_calls=cached_tool_calls,
    )

    with uow_factory() as uow:
        run = uow.runs.get(payload["run_id"])
        observation.error_code = run.error.code if run and run.error else None
        observation.audit_calls = len(uow.runs.list_tool_calls(payload["run_id"]))
        world = uow.worlds.get(session.session_id)
        observation.world_version = world.version if world else 0
        observation.world_entities = tuple(sorted(node["key"] for node in world.snapshot["nodes"])) if world else ()

    if confirmation:
        # The world is read before the confirmation is acted on, so the
        # report can show that a proposal changes nothing by itself.
        observation.world_version_before_confirmation = observation.world_version
        try:
            confirmations.act(confirmation["confirmation_id"], approve=scenario.expect.approve)
        except ApplicationError as exc:
            observation.approval_error = exc.code
        with uow_factory() as uow:
            world = uow.worlds.get(session.session_id)
            observation.world_version = world.version if world else 0
            observation.world_entities = tuple(sorted(node["key"] for node in world.snapshot["nodes"])) if world else ()
            run = uow.runs.get(payload["run_id"])
            observation.run_state_after_confirmation = run.state.value if run else None

    if scenario.repeated_key:
        replay = sessions.submit_turn(
            session_id=session.session_id,
            message="the player acts",
            trace_id=f"trace-{scenario.id}-replay",
            idempotency_key=scenario.repeated_key,
        )
        observation.replayed_same_run = replay["run_id"] == payload["run_id"]

    if len(model.calls) > 1:
        second_request = model.calls[1][0]
        assistant_turns = [message for message in second_request if message.get("role") == "assistant"]
        tool_messages = [message for message in second_request if message.get("role") == "tool"]
        observation.tool_result_answered = bool(
            assistant_turns
            and assistant_turns[-1].get("tool_calls")
            and tool_messages
            and all(message.get("tool_call_id") for message in tool_messages)
        )

    return observation


def _differences(expect: Expectation, observed: Observation) -> List[str]:
    """Return the ways the observation differs from the expectation."""
    differences: List[str] = []
    if observed.state != expect.state:
        differences.append(f"state {observed.state!r} != {expect.state!r}")
    if observed.termination_reason != expect.termination_reason:
        differences.append(
            f"termination_reason {observed.termination_reason!r} != {expect.termination_reason!r}"
        )
    if observed.model_calls != expect.model_calls:
        differences.append(f"model_calls {observed.model_calls} != {expect.model_calls}")
    if observed.tools != expect.tools:
        differences.append(f"tools {observed.tools} != {expect.tools}")
    if observed.confirmation != expect.confirmation:
        differences.append(f"confirmation {observed.confirmation} != {expect.confirmation}")
    if observed.world_version != expect.world_version:
        differences.append(f"world_version {observed.world_version} != {expect.world_version}")
    if observed.world_entities != expect.world_entities:
        differences.append(f"world_entities {observed.world_entities} != {expect.world_entities}")
    if expect.run_state_after_confirmation and observed.run_state_after_confirmation != expect.run_state_after_confirmation:
        differences.append(
            f"run_state_after_confirmation {observed.run_state_after_confirmation!r} != {expect.run_state_after_confirmation!r}"
        )
    if observed.error_code != expect.error_code:
        differences.append(f"error_code {observed.error_code!r} != {expect.error_code!r}")
    if observed.tool_error_code != expect.tool_error_code:
        differences.append(f"tool_error_code {observed.tool_error_code!r} != {expect.tool_error_code!r}")
    if observed.approval_error != expect.approval_error:
        differences.append(f"approval_error {observed.approval_error!r} != {expect.approval_error!r}")
    if observed.audit_calls != expect.audit_calls:
        differences.append(f"audit_calls {observed.audit_calls} != {expect.audit_calls}")
    if observed.cached_tool_calls != expect.cached_tool_calls:
        differences.append(
            f"cached_tool_calls {observed.cached_tool_calls} != {expect.cached_tool_calls}"
        )
    if expect.confirmation and observed.world_version_before_confirmation not in (0, None):
        differences.append(
            f"the world changed before the confirmation: {observed.world_version_before_confirmation}"
        )
    if observed.replayed_same_run is not None and not observed.replayed_same_run:
        differences.append("the repeated key did not replay the stored run")
    if observed.tool_result_answered is False:
        differences.append("the tool result was not answered to the model")
    return differences


def run_scenarios(scenarios: Tuple[Scenario, ...] = SCENARIOS) -> List[Result]:
    """Run every scenario and report the differences to its expectation."""
    results: List[Result] = []
    for scenario in scenarios:
        observation = _observe(scenario)
        differences = _differences(scenario.expect, observation)
        results.append(
            Result(
                scenario_id=scenario.id,
                title=scenario.title,
                proves=scenario.proves,
                passed=not differences,
                differences=differences,
                observation=observation,
            )
        )
    return results


def compute_metrics(results: List[Result]) -> Dict[str, Any]:
    """Return the metrics of one run."""
    passed = [result for result in results if result.passed]
    tool_scenarios = [result for result in results if result.observation and result.observation.tools]
    write_scenarios = [
        result
        for result in results
        if result.observation and result.observation.confirmation
    ]
    terminations: Dict[str, int] = {}
    for result in results:
        reason = (result.observation.termination_reason if result.observation else None) or "none"
        terminations[reason] = terminations.get(reason, 0) + 1
    calls = [result.observation.model_calls for result in results if result.observation]
    return {
        "scenario_count": len(results),
        "passed": len(passed),
        "pass_rate": round(len(passed) / len(results), 4) if results else 0.0,
        "tool_selection_accuracy": round(
            len([result for result in tool_scenarios if result.passed]) / len(tool_scenarios), 4
        ) if tool_scenarios else 1.0,
        "write_policy_compliance": round(
            len([
                result
                for result in write_scenarios
                if result.observation and result.observation.world_version_before_confirmation == 0
            ]) / len(write_scenarios),
            4,
        ) if write_scenarios else 1.0,
        "mean_model_calls": round(sum(calls) / len(calls), 3) if calls else 0.0,
        "termination_reasons": terminations,
    }


def render_report(results: List[Result], metrics: Dict[str, Any]) -> str:
    """Return the Markdown report of one run."""
    lines = [
        "# Agent 运行时行为评测",
        "",
        f"生成日期：{date.today().isoformat()}",
        "",
        "复现命令：",
        "",
        "```bash",
        "python -m tests.evaluation.agent_behaviour_runner",
        "```",
        "",
        "## 这个评测测什么",
        "",
        "每个场景用脚本化模型驱动真实的 Agent 运行时，检查运行时自己的行为：",
        "调用了哪个工具、写操作是否等待确认、回合以什么理由结束、花了几次模型调用，",
        "以及幂等键是否只花掉一次模型调用。模型是脚本化的，所以结果确定、可离线复现，",
        "不依赖任何网络或额度。",
        "",
        "## 指标",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 场景数 | {metrics['scenario_count']} |",
        f"| 通过 | {metrics['passed']} |",
        f"| 通过率 | {metrics['pass_rate'] * 100:.1f}% |",
        f"| 工具选择正确率 | {metrics['tool_selection_accuracy'] * 100:.1f}% |",
        f"| 写权限策略遵守率 | {metrics['write_policy_compliance'] * 100:.1f}% |",
        f"| 平均模型调用次数 | {metrics['mean_model_calls']} |",
        "",
        "终止原因分布：",
        "",
        "| 终止原因 | 场景数 |",
        "| --- | --- |",
    ]
    for reason, count in sorted(metrics["termination_reasons"].items()):
        lines.append(f"| `{reason}` | {count} |")
    lines += [
        "",
        "## 场景",
        "",
        "| 场景 | 证明了什么 | 结果 |",
        "| --- | --- | --- |",
    ]
    for result in results:
        verdict = "通过" if result.passed else "未通过：" + "；".join(result.differences)
        lines.append(f"| `{result.scenario_id}` | {result.proves} | {verdict} |")
    lines += [
        "",
        "## 这个评测不测什么",
        "",
        "- 不测语言质量。脚本化模型不会写故事，所以这里没有任何关于文笔、连贯性或设定一致性的结论。",
        "- 不测真实模型的行为。真实模型是否选对工具、是否遵守步数预算，需要另做带真实模型的实验，",
        "  它的结果不能由这份报告代替。",
        "- 不测吞吐和延迟。指标是行为正确性，不是性能。",
        "- 不测真实模型会不会重复问同一个问题。脚本化模型按剧本提问，",
        "  重复提问是剧本写出来的，所以这里测的是运行时的应答方式，不是模型的习惯。",
        "",
        "故事生成质量由 `scripts/eval/` 下的评测脚本和 `docs/reports/evaluation/` 下的历史报告负责，",
        "两者互不代替。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the behaviour of the agent runtime.")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_PATH), help="where the Markdown report is written")
    parser.add_argument("--json", default="", help="where the raw result is written")
    args = parser.parse_args()

    results = run_scenarios()
    metrics = compute_metrics(results)
    report = render_report(results, metrics)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nThe report was written to {target}")
    return 0 if metrics["pass_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
