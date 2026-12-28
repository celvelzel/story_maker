# 工具预算按风险级别分配 ADR

状态：已实施
日期：2026-12-28
关联：[平台契约](../api/platform-contract.md)、[回合幂等与占位 ADR](turn-idempotency-contract.md)、[只读工具去重与本地一致性检查 ADR](tool-read-deduplication-and-local-consistency.md)

## 决策摘要

1. **工具预算不再是一个池子，而是按风险级别分开。** 读调用有读额度，写提议有写额度。
2. **额度用完时以具名终止原因 `tool_budget_exhausted` 结束**，不再借用 `max_steps`。
3. **默认值就是一直以来的行为**：读额度跟随步数上限，写额度是 1，
   也就是一个回合最多产生一个写入提议。

## 为什么做这件事

### 一、一个池子分不清是谁用完的

原来只有一个 `max_tool_calls`：一个回合里所有工具调用加起来的上限。
读和写在这个池子里互相挤占——一个 Agent 多读两次，写的机会就没了；
而额度用尽时报的是 `max_steps`，于是"步数用完了"和"工具次数用完了"，
以及"读额度用完了"和"写额度用完了"，全都被说成同一句话。

项目一直强调**具名的终止原因**（`final_answer` / `max_steps` / `unknown_tool` /
`tool_timeout` …），而预算这一项却没能给出自己的名字，这是个缺口。

### 二、读和写不是一回事

- **读**（`query_world_state`、`check_story_consistency`、资料检索）回答问题，不改变世界。
- **写**（`update_world_state`）提出一个对世界的改动，而且这个改动要等人确认。

两者的代价和风险不在一个量级上，用一个额度管它们，等于假装它们一样贵。

### 三、"只读 Agent"是一个真实的部署形态

有的部署需要一个**只能读、不能碰世界**的 Agent：它做审阅、做观察、做建议，
但绝不提出写入。这种 Agent 现在可以直接配置出来，写额度设成 `0`。

## 决策细节

### 额度的定义

| 额度 | 数的是什么 | 缺省 | 环境变量 |
| --- | --- | --- | --- |
| 读额度 | 只读工具的调用次数 | 跟随步数上限 | `AGENT_MAX_READ_TOOL_CALLS` |
| 写额度 | **产生了写入提议**的次数 | `1` | `AGENT_MAX_WRITE_PROPOSALS` |

写额度数的是"提议"，不是"尝试"：一次被白名单拒绝的写入没有改变任何东西，
不该消耗世界的额度，因此模型可以改正它再试。

### 检查的时机与顺序

每次工具调用在**执行之前**检查它所属类别的额度：

1. 先看总工具调用上限（`max_tool_calls`），超了就以 `max_steps` 结束——这一步没有变。
2. 再看该风险级别自己的额度，超了以 `tool_budget_exhausted` 结束。

第 1 步在前，是为了让默认值下的行为与从前完全一致：缺省时读额度等于总上限，
所以第 1 步先触发，报的还是 `max_steps`。

被额度拒绝的调用会留下审计记录（工具名、风险级别、用了多少、上限是多少），
但**不会执行**，所以 `tool_results` 里没有它。

### 新的终止原因

`tool_budget_exhausted` 与 `max_steps` 的区别：

| | `max_steps` | `tool_budget_exhausted` |
| --- | --- | --- |
| 说的是 | 回合的步数或总工具次数用完了 | 某一类工具自己的额度用完了 |
| 额度 | 整个回合一份 | 读和写各一份 |
| 怎么调 | `AGENT_MAX_STEPS` | `AGENT_MAX_READ_TOOL_CALLS` / `AGENT_MAX_WRITE_PROPOSALS` |

错误里带上了额度本身：`risk_level`、`budget`、`spent`，以及两个额度的当前值。

## 代价与边界

| 项目 | 情况 |
| --- | --- |
| 默认行为 | **完全不变**：读额度跟随步数上限，写额度是 1，而一次写入提议本来就会结束回合 |
| 写额度为 0 | 任何写入尝试都被拒绝，回合以 `tool_budget_exhausted` 结束 |
| 写额度大于 1 | 目前没有区别：第一次写入提议就会结束回合。额度是为"一回合多个提议"预留的 |
| 跨回合 | 额度不跨回合累计，每个回合重新计数 |
| 与去重的关系 | 读额度数的是**调用次数**，缓存命中的重复读同样计数；去重省的是代价，不是额度 |

## 实现

| 位置 | 职责 |
| --- | --- |
| `src/agent/runtime.py` | 两个额度、两个计数器、执行前的额度检查、命中时的审计信息 |
| `src/agent/contracts.py` | `TerminationReason.TOOL_BUDGET_EXHAUSTED` |
| `apps/api/main.py` | `build_tool_budgets()` 读环境变量并校验；`read_non_negative_int` 允许 0 |
| `tests/evaluation/agent_behaviour_cases.py` | 场景可以给运行时指定额度 |

## 验证

```bash
python -m pytest tests/agent/test_runtime_budget.py tests/api/test_run_budget.py -q
python -m tests.evaluation.agent_behaviour_runner
python -m pytest -m "not model and not network" -q
```

- `tests/agent/test_runtime_budget.py`：缺省额度与从前一致；读额度用完时以自己的原因结束；
  读额度不影响写额度；写额度为 0 时 Agent 变成读者；被拒绝的写入不消耗写额度。
- `tests/api/test_run_budget.py`：环境变量能分配额度；`0` 是允许的；非法值被拒绝；
  装配层把额度交给运行时。
- 行为评测新增场景 `the_tool_budget_is_spent_with_a_reason_of_its_own`，13 个场景 100% 通过。

全量离线回归 **546 passed / 13 skipped**，架构门禁 **10 passed**。
