# Agent 运行时行为评测

生成日期：2026-12-28

复现命令：

```bash
python -m tests.evaluation.agent_behaviour_runner
```

## 这个评测测什么

每个场景用脚本化模型驱动真实的 Agent 运行时，检查运行时自己的行为：
调用了哪个工具、写操作是否等待确认、回合以什么理由结束、花了几次模型调用，
以及幂等键是否只花掉一次模型调用。模型是脚本化的，所以结果确定、可离线复现，
不依赖任何网络或额度。

## 指标

| 指标 | 数值 |
| --- | --- |
| 场景数 | 13 |
| 通过 | 13 |
| 通过率 | 100.0% |
| 工具选择正确率 | 100.0% |
| 写权限策略遵守率 | 100.0% |
| 平均模型调用次数 | 1.615 |

终止原因分布：

| 终止原因 | 场景数 |
| --- | --- |
| `final_answer` | 5 |
| `invalid_arguments` | 1 |
| `max_steps` | 1 |
| `model_error` | 1 |
| `none` | 3 |
| `tool_budget_exhausted` | 1 |
| `unknown_tool` | 1 |

## 场景

| 场景 | 证明了什么 | 结果 |
| --- | --- | --- |
| `final_answer_completes` | 模型不再调工具时，运行时立即结束回合。 | 通过 |
| `write_waits_for_confirmation` | Agent 只能提议写入，人确认后世界才会变。 | 通过 |
| `rejected_write_changes_nothing` | 人已拒绝的提案不会动世界。 | 通过 |
| `write_outside_the_allowlist_is_refused` | 写权限是一份独立的白名单，不是世界词汇。 | 通过 |
| `stale_world_version_is_refused` | 世界版本在写入落地时校验，不是在提议时。 | 通过 |
| `unknown_tool_is_reported` | 运行时不认识的工具会以明确的原因结束回合。 | 通过 |
| `invalid_arguments_are_reported` | 非法 JSON 的参数不会到达工具。 | 通过 |
| `model_failure_is_reported` | 模型服务商错误以客户端可处理的原因结束回合。 | 通过 |
| `the_step_budget_is_enforced` | 不断调工具的 Agent 会被运行时断掉。 | 通过 |
| `the_tool_result_is_answered_to_the_model` | 工具结果带着它回答的那次调用回到模型，模型据此给出终答。 | 通过 |
| `the_same_read_is_executed_once` | 同一个只读问题问两遍，只付一次工具代价；两次调用各自拿到答案。 | 通过 |
| `the_tool_budget_is_spent_with_a_reason_of_its_own` | 某一类工具的额度用完时，回合以自己的原因结束，而不是含糊地说步数用完。 | 通过 |
| `one_key_costs_one_model_call` | 重复请求重放已存的回合，不会再付一次模型的钱。 | 通过 |

## 这个评测不测什么

- 不测语言质量。脚本化模型不会写故事，所以这里没有任何关于文笔、连贯性或设定一致性的结论。
- 不测真实模型的行为。真实模型是否选对工具、是否遵守步数预算，需要另做带真实模型的实验，
  它的结果不能由这份报告代替。
- 不测吞吐和延迟。指标是行为正确性，不是性能。
- 不测真实模型会不会重复问同一个问题。脚本化模型按剧本提问，
  重复提问是剧本写出来的，所以这里测的是运行时的应答方式，不是模型的习惯。

故事生成质量由 `scripts/eval/` 下的评测脚本和 `docs/reports/evaluation/` 下的历史报告负责，
两者互不代替。
