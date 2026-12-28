"""Compare a run with the runtime prompt against one without it.

The runtime already tells the model which tools it has.  What it did
not tell the model was when to stop asking.  This experiment measures
whether a prompt that does say so changes anything, so the decision to
keep the prompt is made on numbers instead of on taste.

    python -m tests.evaluation.agent_prompt_experiment
    python -m tests.evaluation.agent_prompt_experiment --repeats 3

Every run needs a real provider; the script refuses to report a
comparison it did not make.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agent.model import OpenAICompatibleModel
from src.agent.prompt import RUNTIME_PROMPT_VERSION, build_runtime_prompt
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway


DEFAULT_REPORT_PATH = Path("docs/reports/evaluation/prompt-experiment.md")


@dataclass(frozen=True)
class ExperimentScenario:
    """One question to ask a real model, with and without the prompt."""

    id: str
    title: str
    message: str
    #: Whether the run is expected to reach a written proposal.
    expects_write: bool = False


SCENARIOS: Tuple[ExperimentScenario, ...] = (
    ExperimentScenario(
        id="answer_a_question",
        title="回答一个不需要工具的问题",
        message="In one sentence, what kind of story does this engine tell?",
    ),
    ExperimentScenario(
        id="read_the_world",
        title="读取空世界",
        message="What is in the world right now? Use the world state tool.",
    ),
    ExperimentScenario(
        id="propose_a_write",
        title="提议写入世界",
        message="Record that Ada is a person who guards the gate. Propose the write.",
        expects_write=True,
    ),
)


@dataclass
class RunRecord:
    """What one run of one scenario did."""

    scenario_id: str
    variant: str
    termination_reason: Optional[str]
    steps: int
    tool_calls: int
    answered: bool
    reached_confirmation: bool
    seconds: float
    text_length: int = 0
    error: Optional[str] = None


@dataclass
class VariantSummary:
    """The numbers of one variant."""

    variant: str
    runs: List[RunRecord] = field(default_factory=list)

    @property
    def answered_rate(self) -> float:
        if not self.runs:
            return 0.0
        return round(sum(1 for run in self.runs if run.answered) / len(self.runs), 3)

    @property
    def confirmation_rate(self) -> float:
        if not self.runs:
            return 0.0
        return round(sum(1 for run in self.runs if run.reached_confirmation) / len(self.runs), 3)

    @property
    def mean_steps(self) -> float:
        if not self.runs:
            return 0.0
        return round(sum(run.steps for run in self.runs) / len(self.runs), 2)

    @property
    def mean_tool_calls(self) -> float:
        if not self.runs:
            return 0.0
        return round(sum(run.tool_calls for run in self.runs) / len(self.runs), 2)

    @property
    def mean_seconds(self) -> float:
        if not self.runs:
            return 0.0
        return round(sum(run.seconds for run in self.runs) / len(self.runs), 2)


def _build_model() -> Optional[OpenAICompatibleModel]:
    """Return the configured model, or None when there is no provider."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except Exception:
        return None
    client_kwargs: Dict[str, Any] = {"api_key": api_key}
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    if base_url:
        client_kwargs["base_url"] = base_url
    model = os.getenv("OPENAI_MODEL", "").strip()
    if not model:
        return None
    return OpenAICompatibleModel(OpenAI(**client_kwargs), model=model)


def _run_once(model: OpenAICompatibleModel, scenario: ExperimentScenario, *, with_prompt: bool, max_steps: int) -> RunRecord:
    """Run one scenario once, with or without the runtime prompt."""
    registry = ToolRegistry(default_world_tools())
    prompt = build_runtime_prompt(registry.schemas(), max_steps=max_steps) if with_prompt else None
    runtime = AgentRuntime(
        model,
        registry,
        max_steps=max_steps,
        total_timeout_seconds=float(os.getenv("AGENT_TOTAL_TIMEOUT_SECONDS", "") or 180.0),
        system_prompt=prompt,
        prompt_version=RUNTIME_PROMPT_VERSION if with_prompt else None,
    )
    started = time.perf_counter()
    result = runtime.run(
        session_id="experiment",
        user_input=scenario.message,
        tool_context=ToolContext("experiment", f"run-{time.time_ns()}", WorldStateGateway()),
    )
    reason = result.run.termination_reason.value if result.run.termination_reason else None
    return RunRecord(
        scenario_id=scenario.id,
        variant="with_prompt" if with_prompt else "without_prompt",
        termination_reason=reason,
        steps=result.run.step_count,
        tool_calls=len(result.tool_results),
        answered=reason == "final_answer",
        reached_confirmation=result.confirmation is not None,
        seconds=round(time.perf_counter() - started, 2),
        text_length=len(result.text or ""),
        error=result.run.error.code if result.run.error else None,
    )


def run_experiment(repeats: int, *, max_steps: int) -> Tuple[List[VariantSummary], List[str]]:
    """Run every scenario with and without the prompt."""
    model = _build_model()
    notes: List[str] = []
    if model is None:
        notes.append("no provider is configured, so no comparison was made")
        return [], notes

    summaries = {variant: VariantSummary(variant=variant) for variant in ("with_prompt", "without_prompt")}
    for scenario in SCENARIOS:
        for repeat in range(repeats):
            for with_prompt in (False, True):
                record = _run_once(model, scenario, with_prompt=with_prompt, max_steps=max_steps)
                summaries[record.variant].runs.append(record)
                print(
                    f"  {scenario.id:<20} {record.variant:<15} "
                    f"reason={record.termination_reason} steps={record.steps} tools={record.tool_calls} "
                    f"{record.seconds}s",
                    flush=True,
                )
    return list(summaries.values()), notes


def render_report(summaries: List[VariantSummary], notes: List[str], *, model_name: str, repeats: int) -> str:
    """Return the Markdown report of the comparison."""
    lines = [
        "# 运行时提示的对照实验",
        "",
        f"生成日期：{date.today().isoformat()}",
        "",
        f"模型：`{model_name}`　每个场景每个变体跑 {repeats} 次",
        "",
        "复现命令：",
        "",
        "```bash",
        "python -m tests.evaluation.agent_prompt_experiment --repeats 3",
        "```",
        "",
        "## 这份实验问什么",
        "",
        "运行时一直把工具清单（`tools` 参数）传给模型，所以模型**知道有哪些工具**。",
        "它不知道的是**什么时候该停**——于是在空世界上反复查询，直到预算耗尽。",
        "",
        "这份实验比较两种运行：",
        "",
        "- **without_prompt**：只有工具清单，没有 system 消息（改动前的行为）；",
        "- **with_prompt**：多一段 system 消息，说明「先查后答」「写操作要等人确认」",
        "  「资料不足就明说」和「最多 N 步内给出终答」。",
        "",
        "**提示词本身不改变权限**：写权限仍在工具白名单和策略层，写入仍然要等人确认。",
        "",
    ]
    if notes:
        lines += ["> **注意**：", *[f"> - {note}" for note in notes], ""]
    lines += [
        "## 结果",
        "",
        "| 变体 | 给出终答 | 到达确认 | 平均步数 | 平均工具调用 | 平均耗时 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for summary in summaries:
        lines.append(
            f"| `{summary.variant}` | {summary.answered_rate * 100:.0f}% | "
            f"{summary.confirmation_rate * 100:.0f}% | {summary.mean_steps} | "
            f"{summary.mean_tool_calls} | {summary.mean_seconds}s |"
        )
    lines += ["", "### 逐次记录", "", "| 场景 | 变体 | 终止原因 | 步数 | 工具调用 | 耗时 |", "| --- | --- | --- | --- | --- | --- |"]
    for summary in summaries:
        for run in summary.runs:
            lines.append(
                f"| `{run.scenario_id}` | `{run.variant}` | `{run.termination_reason}` | "
                f"{run.steps} | {run.tool_calls} | {run.seconds}s |"
            )
    lines += [
        "",
        "## 这个实验不测什么",
        "",
        "- 不测语言质量。两种变体都只记录回答的**长度**，不评价文笔。",
        "- 不测统计显著性。样本是几次运行，不是几千次；能看出方向，不能当结论。",
        "- 不测别的模型。换一个模型要重跑，因为模型自己的倾向差别很大。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare a run with the runtime prompt against one without it.")
    parser.add_argument("--repeats", type=int, default=3, help="how many times each scenario runs per variant")
    parser.add_argument("--max-steps", type=int, default=4, help="the step budget of each run")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_PATH), help="where the Markdown report is written")
    args = parser.parse_args()

    model_name = os.getenv("OPENAI_MODEL", "").strip() or "the configured default"
    print(f"Comparing prompt variants against {model_name}", flush=True)
    summaries, notes = run_experiment(args.repeats, max_steps=args.max_steps)
    report = render_report(summaries, notes, model_name=model_name, repeats=args.repeats)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8")
    print(json.dumps(
        {
            "model": model_name,
            "variants": [
                {
                    "variant": summary.variant,
                    "runs": len(summary.runs),
                    "answered_rate": summary.answered_rate,
                    "confirmation_rate": summary.confirmation_rate,
                    "mean_steps": summary.mean_steps,
                    "mean_tool_calls": summary.mean_tool_calls,
                }
                for summary in summaries
            ],
            "notes": notes,
        },
        indent=2,
        ensure_ascii=False,
    ))
    print(f"\nThe report was written to {target}")
    return 0 if summaries else 2


if __name__ == "__main__":
    raise SystemExit(main())
