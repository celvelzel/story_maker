# Changelog

本项目按"一个行为一个提交"记录。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号参考 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

### 修复
- CI 的 legacy 作业没装 pyvis，知识图谱可视化退回静态页，导致可视化契约的 3 个用例失败。
  pyvis 只在 `requirements.txt` 里，legacy 作业只装了 `requirements-api.txt` 与 streamlit，
  现在该作业补装与 `requirements.txt` 相同下界的 pyvis。
- 工具调用审计记录的读回顺序在系统时钟重复时变成随机：同一回合的两次提议常常读到同一时刻，
  排序退化为按随机标识符比较，顺序与提议顺序不符。记录时间现在在重复时向前挪一微秒，
  顺序恢复为提议顺序，内存、SQLite 与 PostgreSQL 一致。

### 新增
- 工具预算按风险级别分开：读调用和写提议各有自己的额度，额度用完时回合以具名终止原因
  `tool_budget_exhausted` 结束，不再借用 `max_steps`。缺省值与从前一致（读额度跟随步数上限，
  写额度是 1）。新增 `AGENT_MAX_READ_TOOL_CALLS` 与 `AGENT_MAX_WRITE_PROPOSALS`，
  写额度设成 `0` 就是只读 Agent。见[工具预算与风险级别 ADR](docs/design/tool-budget-by-risk-level.md)。
- API 服务现在在启动时读仓库根目录的 `.env`，演示脚本与真实模型观测共用同一个读取器
  （`src/utils/env_file.py`）。已经导出的环境变量仍然优先。
- 行为评测新增"工具额度用完时以具名原因结束"场景，场景数 12 → 13。
- 新增[项目现状全景](docs/project/current-state.zh.md)：把当前全部能力整理成一份台账，每项写明做了什么、为什么、代码位置、验证命令与边界。

### 变更
- README（双语）按当前功能重写：新增"现在的数字"、工具预算与去重两项能力、
  新的环境变量表，并说明离线演示如何与仓库里的 `.env` 共存。

## [0.1.0] - 2026-12-28

### 修复
- 工具结果回传不符合提供方的工具调用协议：第二轮模型请求缺少 assistant 的 `tool_calls`
  与 `tool_call_id`，多数兼容服务会返回 400。真实模型在此之前无法完成一个回合。
- 演示脚本现在读取仓库根目录的 `.env`，已导出的环境变量仍然优先。
  之前只有 Streamlit 入口读 `.env`，FastAPI 路径和演示脚本必须先手工导出。
- 回合时间预算的缺省值从 30 秒提高到 180 秒，占位租期从 120 秒提高到 240 秒。
  实测一个带 reasoning 的真实模型跑完一轮要 97 秒（三次模型调用），
  旧的预算会让回合在模型答完之前以 `total_timeout` 结束。
- 一致性检查用例原先构造的互斥关系对不是真正互斥的一对（`located_at` 与 `enemy_of`），
  规则层从未把它当作冲突。改为真实互斥的 `ally_of` / `enemy_of`。

### 变更
- **Agent 的一致性检查不再发网络请求。** 它原先会调用故事主流程的模型辅助冲突检测层，
  一次便宜的本地读因此变成工具里的一次网络调用（实测约 8.2 秒），而且用的还是另一个客户端
  与另一套配置。现在只跑确定性的规则层与时间层，故事主流程的仲裁行为完全不变。
  Agent 工具因此看不到 LLM 层的语义矛盾——这是一次能力削减，写在这里以免被误读成优化。

### 新增
- 回合预算可配置：`AGENT_MAX_STEPS`、`AGENT_TOTAL_TIMEOUT_SECONDS`，
  并在装配时校验预算必须短于幂等占位租期。
- 模型设置按组解析：地址决定用哪一组，凭据不跨组。
- live 演示模式在提供方不可用时拒绝退回离线演示模型。
- 真实模型冒烟观测脚本与三个模型的对照记录。
- 运行时提示契约（`AGENT_RUNTIME_PROMPT`），默认关闭。
- 一页项目卡、面试问答、MIT 许可证。
- 回合幂等占位协议：幂等键在调用模型之前被占住，重复请求返回 `202` 且不产生第二次模型调用，
  同键异内容返回 `409`，下落不明返回 `409 turn_outcome_unknown` 且不自动重跑。
- 端到端演示脚本与离线可复现的 Agent 行为评测（12 个场景）。
- 架构门禁增至 10 道，CI 增加演示作业、真实 PostgreSQL 与真实 Qdrant 作业。
- 项目亮点清单：每条主张对应代码位置与验证命令。
- 只读工具调用在运行内去重：参数相同的只读调用只执行一次，命中时复用结果并把
  `tool_call_id` 重新绑定到本次调用；写工具永远不走缓存，且执行后清空缓存。
- [只读工具去重与本地一致性检查 ADR](docs/design/tool-read-deduplication-and-local-consistency.md)。
- 行为评测新增"同一个只读查询只执行一次"场景，场景数 11 → 12。

[未发布]: https://github.com/celvelzel/story_maker/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/celvelzel/story_maker/releases/tag/v0.1.0
