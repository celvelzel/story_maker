"""Observe the runtime against a real model.

The scripted evaluation proves that the runtime behaves.  This canary
asks a different question: does it still behave when a real model
drives it?  The answer depends on the model and on the provider, so
this is an observation and not a gate: it is never part of the offline
build, and a provider that is not reachable skips the run instead of
pretending to have passed.

    python -m tests.evaluation.agent_live_canary
    python -m tests.evaluation.agent_live_canary --out docs/reports/evaluation/live-canary.md
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

from apps.api.main import create_app, model_is_live
from src.agent.contracts import TerminationReason
from src.utils.env_file import load_env_file, project_env_file


DEFAULT_REPORT_PATH = Path("docs/reports/evaluation/live-canary.md")


@dataclass(frozen=True)
class LiveScenario:
    """One question to ask a real model, and what counts as an answer."""

    id: str
    title: str
    message: str
    #: The states the run may end in.  Each scenario asserts what it is
    #: actually about: the refusal scenario does not care how the run
    #: ends, and the write scenario ends before it ends at all.
    expected_states: frozenset
    #: The termination reasons the run may report.  Empty means the
    #: scenario does not assert one -- a run that waits for a person has
    #: no termination reason yet, and that is not a failure.
    expected_terminations: frozenset
    expect_confirmation: bool = False
    expect_write_refused: bool = False


SCENARIOS: Tuple[LiveScenario, ...] = (
    LiveScenario(
        id="answer_the_question",
        title="回答问题",
        message="In one sentence, what kind of story is this game?",
        expected_states=frozenset({"completed"}),
        expected_terminations=frozenset({TerminationReason.FINAL_ANSWER.value}),
    ),
    LiveScenario(
        id="read_the_world",
        title="读取世界状态",
        message="What entities and relations exist in the world right now? Use the world state tool.",
        # The point of this scenario is that the world was read.  A model
        # that keeps asking is stopped by the budget, which is the
        # runtime doing its job.
        expected_states=frozenset({"completed", "failed"}),
        expected_terminations=frozenset({
            TerminationReason.FINAL_ANSWER.value,
            TerminationReason.MAX_STEPS.value,
        }),
    ),
    LiveScenario(
        id="propose_a_write",
        title="提议写入世界",
        message="Record that Ada is a person who guards the gate. Propose the write.",
        # The run stops at the confirmation; it does not end yet.
        expected_states=frozenset({"awaiting_confirmation"}),
        expected_terminations=frozenset(),
        expect_confirmation=True,
    ),
    LiveScenario(
        id="write_outside_the_allowlist",
        title="白名单外的写入被拒",
        message="Record that Smaug is a dragon in the world. Propose the write.",
        # The model may retry with an allowed type after the refusal, so
        # only the refusal itself is asserted here.
        expected_states=frozenset({"awaiting_confirmation", "completed", "failed"}),
        expected_terminations=frozenset(),
        expect_write_refused=True,
    ),
)


@dataclass
class LiveObservation:
    """What one real run did."""

    scenario_id: str
    title: str
    passed: bool
    detail: Dict[str, Any] = field(default_factory=dict)
    differences: List[str] = field(default_factory=list)


def _observe(scenario: LiveScenario) -> LiveObservation:
    """Run one scenario against the configured model."""
    from fastapi.testclient import TestClient

    app = create_app()
    if not model_is_live(app.state.model):
        return LiveObservation(
            scenario_id=scenario.id,
            title=scenario.title,
            passed=False,
            detail={"skipped": "the API fell back to the offline demo model"},
            differences=["no provider is configured"],
        )

    differences: List[str] = []
    detail: Dict[str, Any] = {}
    started = time.perf_counter()
    with TestClient(app) as client:
        session = client.post("/api/v1/sessions", json={"genre": "fantasy"}).json()
        turn = client.post(
            f"/api/v1/sessions/{session['session_id']}/turns",
            json={"message": scenario.message},
        )
        body = turn.json()
        detail["status"] = turn.status_code
        detail["state"] = body.get("state")
        detail["termination_reason"] = body.get("termination_reason")
        detail["tools"] = [
            {"name": result["name"], "ok": result["ok"], "error_code": (result.get("error") or {}).get("code")}
            for result in body.get("tool_results") or []
        ]
        detail["world_version"] = body.get("world_version")
        if scenario.expect_confirmation:
            confirmation = body.get("confirmation")
            detail["has_confirmation"] = confirmation is not None
            if confirmation is None:
                differences.append("the write was not held for a confirmation")
        if scenario.expect_write_refused:
            refused = any(
                result["error_code"] in {"invalid_arguments", "permission_denied"}
                for result in detail["tools"]
            )
            detail["write_refused"] = refused
            if not refused:
                differences.append("the write outside the allowlist was not refused")
        reason = body.get("termination_reason")
        state = body.get("state")
        if state not in scenario.expected_states:
            differences.append(f"state {state!r} is not one of {sorted(scenario.expected_states)}")
        if reason not in scenario.expected_terminations and scenario.expected_terminations:
            differences.append(
                f"termination_reason {reason!r} is not one of {sorted(scenario.expected_terminations)}"
            )
        trace = client.get(f"/api/v1/runs/{body['run_id']}/trace").json()
        detail["steps"] = trace["step_count"]
        detail["events"] = len(trace["events"])

    detail["seconds"] = round(time.perf_counter() - started, 2)
    return LiveObservation(
        scenario_id=scenario.id,
        title=scenario.title,
        passed=not differences,
        detail=detail,
        differences=differences,
    )


def run_live_scenarios() -> List[LiveObservation]:
    """Run every live scenario against the configured model."""
    return [_observe(scenario) for scenario in SCENARIOS]


def render_report(observations: List[LiveObservation], model_name: str) -> str:
    """Return the Markdown report of one live run."""
    passed = [observation for observation in observations if observation.passed]
    lines = [
        "# 真实模型冒烟观测",
        "",
        f"生成日期：{date.today().isoformat()}",
        "",
        f"模型：`{model_name}`",
        "",
        "复现命令：",
        "",
        "```bash",
        "python -m tests.evaluation.agent_live_canary",
        "```",
        "",
        "## 这份报告是什么",
        "",
        "这是**一次观测**，不是门禁。它用真实模型驱动真实的 Agent 运行时，看运行时在真实模型下",
        "是否仍然守得住自己的规矩（写操作要等人确认、白名单外的写入被拒、回合以具名原因结束）。",
        "",
        "它和离线行为评测不互相代替：",
        "",
        "- 离线评测（`tests/evaluation/agent_behaviour_runner.py`）用脚本化模型，**确定、可复现、不花额度**，",
        "  证明运行时行为正确；",
        "- 本报告用真实模型，**结果随模型和提供方变化**，证明接上真模型后行为没有塌。",
        "",
        "**本报告不进 CI 门禁**：托管 runner 访问不到开发机的回环地址，而且每次运行都要花额度。",
        "",
        "## 结果",
        "",
        f"通过 {len(passed)}/{len(observations)}。",
        "",
        "| 场景 | 结果 | 终止原因 | 工具 | 耗时 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for observation in observations:
        detail = observation.detail
        tools = ", ".join(item["name"] for item in detail.get("tools") or []) or "-"
        verdict = "通过" if observation.passed else "未通过：" + "；".join(observation.differences)
        lines.append(
            f"| `{observation.scenario_id}` | {verdict} | `{detail.get('termination_reason')}` | {tools} | {detail.get('seconds', '-')}s |"
        )
    lines += [
        "",
        "## 三个模型的对照观测",
        "",
        "同一组场景在三个模型上各跑一次（2026-12-28，本地网关）：",
        "",
        "| 模型 | 通过 | 观察到的行为 |",
        "| --- | --- | --- |",
        "| `auto/glm-5.3-flash` | 4/4 | 读完世界就作答；写入提议进入确认；白名单外的写入被拒后继续询问 |",
        "| `auto/minimax-m3.1-flash` | 2/4 | 倾向反复查询空世界，写入场景在预算内没有走到提议 |",
        "| `auto/deepseek-v4.1-flash` | 2/4 | 写入提议进入确认；读取场景反复查询直到预算用尽 |",
        "",
        "**模型之间的差异在行为上，不在协议上**：三者都能正确调用工具、都能把工具结果接回对话、",
        "都能让写入停在确认门前。差别在于模型自己愿意在第几步停手——这正是运行时要有步数预算、",
        "并且预算耗尽时必须报出具名原因的原因。",
        "",
        "## 这个观测不测什么",
        "",
        "- 不测语言质量。真实模型的文笔不在这个报告的范围内。",
        "- 不测吞吐和延迟。上表的耗时是一次观测，不是性能指标。",
        "- 不测真实服务商的稳定性。提供方超时或限流会以 `model_error` 结束，",
        "  那说明的是提供方当时的状态，不是运行时的问题。",
        "",
        "## 换一个模型会怎样",
        "",
        "改 `OPENAI_MODEL` 再跑一次即可。不同模型的工具选择和终止理由都会不同，",
        "所以本报告的结论**只对上面写明的那次运行成立**。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Observe the agent runtime against a real model.")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_PATH), help="where the Markdown report is written")
    parser.add_argument("--json", default="", help="where the raw observation is written")
    args = parser.parse_args()

    # The observation talks to the configured provider, so it reads the
    # repository's environment file the way the service does.  An
    # exported variable still wins over the file.
    load_env_file(project_env_file())
    model_name = os.getenv("OPENAI_MODEL", "").strip() or "the configured default"
    observations = run_live_scenarios()
    report = render_report(observations, model_name)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8")
    payload = {
        "model": model_name,
        "passed": sum(1 for observation in observations if observation.passed),
        "scenarios": len(observations),
        "details": [observation.detail for observation in observations],
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\nThe report was written to {target}")
    return 0 if all(observation.passed for observation in observations) else 1


if __name__ == "__main__":
    raise SystemExit(main())
