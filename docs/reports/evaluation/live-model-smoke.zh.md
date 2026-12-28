# 真实模型链路观测

日期：2026-12-28

## 这是什么

这是**一次真实运行的记录**，不是门禁，也不是稳定结论。

它记录的是：把 Agent 运行时接到一个真实的 OpenAI 兼容服务上之后，整条链路
（读世界 → 调工具 → 把工具结果接回模型 → 提议写入 → 停在人工确认前）是否真的能走通。

换模型或换提供方，结果可能不同。这份记录的结论**只对下面写明的那次运行成立**。

## 这次观测的环境

| 项 | 值 |
| --- | --- |
| 服务地址 | `http://127.0.0.1:3425/v1`（本机 OpenAI 兼容网关） |
| 模型 | `auto/glm-5.3-flash` |
| 步数预算 | `AGENT_MAX_STEPS=4` |
| 时间预算 | `AGENT_TOTAL_TIMEOUT_SECONDS=120` |
| 占位租期 | `TURN_RESERVATION_LEASE_SECONDS=300` |

## 复现命令

```bash
export OPENAI_BASE_URL=http://127.0.0.1:3425/v1
export OPENAI_API_KEY=<你的网关密钥>
export OPENAI_MODEL=auto/glm-5.3-flash
export AGENT_MAX_STEPS=4
export AGENT_TOTAL_TIMEOUT_SECONDS=120
export TURN_RESERVATION_LEASE_SECONDS=300

python scripts/demo/run_agent_demo.py --mode live \
  --message "I walk into the ruined hall and meet its keeper. Record the keeper in the world." \
  --out reports/agent_demo_live.json

python -m tests.evaluation.agent_live_canary
```

## 观察到的完整链路

一次真实回合按下面的顺序走完：

| 步骤 | 工具 | 结果 | 耗时 |
| --- | --- | --- | --- |
| 1 | `query_world_state` | 成功，世界是空的（0 个实体、0 条关系） | 0.12 ms |
| 2 | `update_world_state` | 成功，**提议**写入，运行时停在等待确认 | 0.18 ms |

回合最终状态：`awaiting_confirmation`，`world_version` 仍是 **0**。

这正是设计要的行为：**模型能提议写入，但写不落地，直到人确认。**

## 三个模型的对照

同一组场景（`tests/evaluation/agent_live_canary.py`）在三个模型上各跑一次：

| 模型 | 通过 | 观察到的行为 |
| --- | --- | --- |
| `auto/glm-5.3-flash` | 4/4 | 读完世界就作答；写入提议进入确认；白名单外的写入被拒后继续询问 |
| `auto/minimax-m3.1-flash` | 2/4 | 倾向反复查询空世界，写入场景在预算内没有走到提议 |
| `auto/deepseek-v4.1-flash` | 2/4 | 写入提议进入确认；读取场景反复查询直到预算用尽 |

**差异在行为上，不在协议上。** 三个模型都能正确调用工具、都能把工具结果接回对话、
都能让写入停在确认门前。差别只在模型自己愿意在第几步停手。

这正是运行时要有步数预算、且预算耗尽时必须报出具名原因（`max_steps`）的原因：
模型的"话多"不能变成无限循环。

## 修好协议之后才有的结果

观测之前，运行时把工具结果按 `{"role": "tool", "content": ...}` 回传，
既没有 assistant 的 `tool_calls` 消息，也没有 `tool_call_id`。
第二轮模型请求因此是畸形请求——多数兼容服务会直接 400。

修复后（见 `src/agent/runtime.py` 与 `src/agent/contracts.py::openai_tool_calls`），
第二轮请求带上完整的消息链，三个模型都能正常继续。

修复前后的差别可以直接看出来：

| | 修复前 | 修复后 |
| --- | --- | --- |
| 真实回合 | 以 `max_steps` 结束，没有终答 | 以 `final_answer` 或等待确认结束 |
| 第二轮请求 | 畸形（缺 `tool_calls` 与 `tool_call_id`） | 符合提供方的工具协议 |

## 工具去重与本地一致性检查之后的复验

改动之后（只读调用去重 + 一致性检查隔离为本地确定性层）重新跑了一次真实模型冒烟，
结果 **4/4 通过**，行为与改动前一致：

| 场景 | 结果 | 终止原因 | 工具 | 耗时 |
| --- | --- | --- | --- | --- |
| `answer_the_question` | 通过 | `final_answer` | `query_world_state` | 10.18s |
| `read_the_world` | 通过 | `final_answer` | `query_world_state` | 12.06s |
| `propose_a_write` | 通过 | — | `check_story_consistency`, `query_world_state`, `update_world_state` | 23.14s |
| `write_outside_the_allowlist` | 通过 | — | `query_world_state`, `update_world_state`, `update_world_state` | 20.46s |

两点值得记下来：

- 模型**仍然会用** `check_story_consistency`，改写后的工具描述没有让它不再选这个工具。
- 这次它调这个工具的整段回合只花了 23.14 秒；改动前，仅这个检查一次就要约 8.2 秒。

复现命令同上（`python -m tests.evaluation.agent_live_canary`）。观测脚本现在和 API 服务一样
读仓库根目录的 `.env`，所以不需要再手工导出那三个变量；导出的变量仍然优先。

这仍然**是一次观测**：换模型或换提供方，结果可能不同。

## 这个观测不测什么

- **不测语言质量。** 真实模型的文笔不在这个报告的范围内。
- **不测吞吐和延迟。** 上面的耗时是一次观测，不是性能指标。
- **不测提供方的稳定性。** 提供方超时或限流会以 `model_error` 结束，
  那说明的是提供方当时的状态，不是运行时的问题。
- **不替代离线行为评测。** 离线的 13 场景评测用脚本化模型，确定、可复现、不花额度，
  它才是"运行时行为正确"的那份证据；这份观测回答的是另一个问题——
  "接上真模型之后，行为有没有塌"。

## 相关文件

- 观测脚本：`tests/evaluation/agent_live_canary.py`
- 观测报告：`docs/reports/evaluation/live-canary.md`
- 端到端演示：`scripts/demo/run_agent_demo.py`
- 离线行为评测：`tests/evaluation/agent_behaviour_runner.py`

