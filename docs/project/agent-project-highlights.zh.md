# 项目亮点清单：每条主张与验证方式

> 想一次看完整个项目（每项能力、代码位置、验证命令与边界），从[项目现状全景](current-state.zh.md)进。

这份文档面向评审者、面试官和下一位维护者。每一行都写清楚三件事：**做了什么**、
**代码在哪**、**怎么验证**。凡是还没有验证过的，都写在最后一节，不混在已经兑现的主张里。

## 一句话定位

StoryWeaver 是一个带长期世界状态、RAG 设定检索和人工确认闸门的单 Agent 叙事系统。
它的工程重点不是"能生成故事"，而是**让 Agent 的每一次行为都可审计、可重放、可拒绝**。

## 可以直接写进简历的六条

1. 设计并实现面向叙事任务的**单 Agent 运行时**：有限工具调用循环，带步数、按风险级别分配的工具额度与总时长**三层预算**，
   以及一套具名的终止原因（`final_answer` / `max_steps` / `unknown_tool` / `model_error` /
   `tool_timeout` …）；通过 FastAPI + SSE + 脱敏 trace 暴露每一轮运行过程。
2. 设计**回合级幂等协议**：幂等键在模型调用之前被占用，重复请求返回 `202` 并附带正在运行的
   run，避免重复计费；同时区分"同键不同内容"（409）、"已知失败可重试"与"结果不明不自动重跑"
   （409）三类情况，用并发测试证明同一请求只触发一次模型调用。
3. 把 Agent 的**写权限与世界观词表分离**，所有世界写入都经人工确认、提案哈希校验与乐观版本
   检查；RAG 侧以文档表作为可见性的唯一权威，向量索引只作为投影。
4. 以**机器可执行的契约治理架构**（10 道门禁：依赖方向、框架归属、唯一实现、游离模块等），
   并建立离线可复现的 **Agent 行为评测**（13 个场景：工具选择、写策略、步数预算、失败归因、
   幂等成本、重复读取去重、工具额度耗尽）与一条命令跑通的端到端演示。
5. 收敛 Agent 的**工具成本与调用边界**：同一次运行里参数相同的只读工具调用只执行一次，
   写操作永不走缓存且执行后清空缓存；一致性检查隔离为本地确定性层，
   把工具里一次约 8.2 秒的网络调用降到毫秒级（并写明这是能力削减，不是纯优化）。
6. 把**工具预算按风险级别分配**：读调用与写提议各有独立额度，额度用尽时以具名终止原因
   `tool_budget_exhausted` 结束；写额度设为 `0` 即可部署一个不能改动世界的只读 Agent。

不要写进简历的话：这个项目**没有**多 Agent 编排，**没有**登录与多用户权限，行为评测**不包含**
故事文笔指标（那部分由另一套评测脚本负责）。

## 系统组成

```
                    ┌──────────────────────────────────────────┐
   玩家 / 客户端 ──▶│ apps/api（FastAPI）                       │
                    │  · 解析请求、映射状态码、返回稳定错误信封    │
                    └───────────────┬──────────────────────────┘
                                    │
                    ┌───────────────▼──────────────────────────┐
                    │ src/application（用例层）                │
                    │  · 会话 / 回合 / 确认                    │
                    │  · 事务边界：读取 → 占位 → 模型 → 提交    │
                    └───────┬───────────────────────┬──────────┘
                            │                       │
            ┌───────────────▼──────────┐  ┌─────────▼─────────────┐
            │ src/agent（Agent 运行时） │  │ src/persistence（存储）│
            │  · 有限循环、步数与超时    │  │  · SQLAlchemy + Alembic │
            │  · 工具注册表、策略、审计   │  │  · 内存 / SQLite / PG │
            └───────┬──────────────────┘  └───────────────────────┘
                    │ 工具调用
            ┌───────▼──────────┐        ┌───────────────────────┐
            │ src/engine（世界）│        │ src/retrieval（RAG）  │
            │  · 版本化世界状态  │        │  · 文档表是可见性权威  │
            └──────────────────┘        └───────────────────────┘
```

## 能力 → 代码 → 验证

| 主张 | 代码位置 | 验证方式 |
| --- | --- | --- |
| 回合是有限循环，结束原因有名字（十二种） | `src/agent/runtime.py`、`src/agent/contracts.py::TerminationReason` | `tests/evaluation/agent_behaviour_cases.py` 的十三个场景；报告 `docs/reports/evaluation/agent-runtime-evaluation.md` |
| 同一个只读问题只付一次工具代价 | `src/agent/runtime.py` | `tests/agent/test_read_deduplication.py`；行为评测的 `the_same_read_is_executed_once` 场景 |
| 读与写各有独立的工具额度，用完时以具名原因结束 | `src/agent/runtime.py`、`apps/api/main.py::build_tool_budgets` | `tests/agent/test_runtime_budget.py`、`tests/api/test_run_budget.py`；[ADR](../design/tool-budget-by-risk-level.md) |
| Agent 的检查工具不发网络请求 | `src/engine/world_state_service.py`、`src/knowledge_graph/conflict_detector.py` | `tests/engine/test_consistency_layers.py`；[ADR](../design/tool-read-deduplication-and-local-consistency.md) |
| Agent 只能写白名单里的类型 | `src/agent/tools/world_tools.py` | 同上，`write_outside_the_allowlist_is_refused` 场景 |
| 写入必须等人确认，确认前世界不变 | `src/application/confirmations.py` | `write_waits_for_confirmation`、`rejected_write_changes_nothing` 场景 |
| 提案与参数绑定，改参数会被识破 | `src/agent/contracts.py::proposal_digest` | `tests/api/test_api.py::test_api_rejects_a_tampered_confirmation` |
| 世界版本过期时拒绝写入 | `src/application/confirmations.py` | `stale_world_version_is_refused` 场景 |
| 文档表是可见性的唯一权威 | `src/retrieval/publication.py` | `tests/retrieval/test_publication.py`；CI 的 `qdrant` 作业跑真实 Qdrant 1.12.5 |
| 重复请求不会花掉第二次模型调用 | `src/application/sessions.py` | `tests/application/test_turn_reservation.py`；跨后端并发用例在 `tests/application/test_backend_contract.py` |
| 同键不同内容会被拒绝 | 同上 | `tests/api/test_turn_idempotency.py` |
| 未预期错误也走统一错误信封，不回显内部原因 | `apps/api/main.py` | `tests/api/test_turn_idempotency.py::test_an_unexpected_failure_uses_the_stable_error_envelope` |
| 每次工具尝试都有审计（风险等级、结果、耗时） | `src/application/audit.py`、`src/persistence/repositories.py` | `tests/agent/test_registry_and_world.py` 与行为评测的 `audit_calls` 断言 |
| 运行可以回看：事件流 + 脱敏 trace | `apps/api/main.py`、`src/application/sessions.py` | `tests/api/test_api.py::test_health_session_turn_and_sse` |
| 依赖方向、框架归属、唯一实现由门禁守住 | `tests/architecture/architecture_contract.py` | `python -m pytest tests/architecture -q`，CI 每次构建都跑 |
| 同一份用例契约在三种后端上表现一致 | `src/persistence/repositories.py` | `tests/application/test_backend_contract.py`，CI 的 `postgres` 作业跑真实 PostgreSQL 16 |
| 整条链路一条命令跑通 | `scripts/demo/run_agent_demo.py` | `python scripts/demo/run_agent_demo.py`；CI 的 `demo` 作业会跑它 |
| 预算是配置，不是写死的常数 | `apps/api/main.py`、`src/agent/runtime.py` | `tests/agent/test_runtime_budget.py`、`tests/api/test_run_budget.py` |
| 环境变量只由一个读取器解析 | `src/utils/env_file.py` | `tests/utils/test_env_file.py`；服务进程读 `.env`，测试进程不继承 |
| 提示词默认不给，用对照实验决定 | `src/agent/prompt.py` | `python -m tests.evaluation.agent_prompt_experiment`（24 次真实调用）；报告 `docs/reports/evaluation/prompt-experiment.md` |
| 真实模型的行为被观测，差异被记录 | `tests/evaluation/agent_live_canary.py` | `python -m tests.evaluation.agent_live_canary`（3 个模型）；报告 `docs/reports/evaluation/live-model-smoke.zh.md` |
| 演示不会把离线模型伪装成真实模型 | `scripts/demo/run_agent_demo.py`、`src/agent/runtime.py` | `tests/api/test_live_model_contract.py` |
| 知识图谱有结构化视图 | `src/knowledge_graph/visualizer.py` | `tests/kg/test_visualizer.py` |

## 工程规模

| 指标 | 数值 | 怎么来的 |
| --- | --- | --- |
| 离线回归 | 546 passed / 13 skipped | `python -m pytest -m "not model and not network" -q`；跳过的是需要真实 PostgreSQL、Qdrant 和可选 fastcoref 的用例 |
| 架构门禁 | 10 道 | `python -m pytest tests/architecture -q`：依赖方向、框架归属、跨包私有名、唯一实现、游离模块、嵌套检出 |
| 行为评测 | 13 个场景，100% 通过 | `python -m tests.evaluation.agent_behaviour_runner` |
| 版本标签 | `v0.1.0` | `git tag` |
| CI 作业 | 7 个 | 轻量平台门禁、端到端演示与行为评测、传统游戏门禁、迁移、真实 PostgreSQL、真实 Qdrant、手动触发的真实模型冒烟 |
| 数据库 | Alembic 到 `0006_sqlite_session_keys` | 空库迁移、带数据升级、旧幂等约束收敛，各有回归用例 |
| 真实模型观测 | 3 个模型、4 个场景 | `python -m tests.evaluation.agent_live_canary`；观测不是门禁，见[真实模型链路观测](../reports/evaluation/live-model-smoke.zh.md) |
| 提示词对照实验 | 24 次真实调用，两变体行为一致 | `python -m tests.evaluation.agent_prompt_experiment`；提示默认关闭，见[提示契约 ADR](../design/agent-runtime-prompt-contract.md) |

数字来自 2026-12-28 的一次完整本地运行；CI 的作业与命令见 `.github/workflows/ci.yml`。

## 三个值得细讲的设计决策

### 1. 幂等键在调用模型之前就被占住

常见的做法是"先跑，跑完再写库，撞上唯一约束就报冲突"。那样重复提交会先花掉一次
模型调用，客户端还拿不到"你的请求已经在跑"这个信息。这里的做法是把占位做成独立的一行，
写在模型调用之前：重复请求读到占位，返回 `202` 和持有它的 run；同一个键配不同内容返回
`409`；上一次尝试下落不明时（进程被杀）不自动重跑，而是要求换一个键。

代价：新增两个字段和一套状态判断。收益：并发重复请求从"两次计费 + 误导性的 409"变成
"零额外开销 + 明确的 202"。

### 2. 写权限和世界词表是两份名单

世界能存哪些实体类型（词表）和 Agent 能写哪些类型（权限）是两件事。世界词表可以随需要
增长，而放宽 Agent 的写权限必须是一个显式决定。写工具因此只接受白名单里的类型，
其余的在工具层被拒绝，并且留下审计。

### 3. 可见性只有一个权威

摄取流程是"写向量 → 短事务发布 → 事务外清理"，读取只看文档表里已发布的那一版。
向量库是投影，不是真相。这样才能回答"这次检索为什么能看到这份资料"，也让索引重建
成为一件可以随时重做、而不影响正确性的事。

## 已知边界与明确不做的事

- **单 Agent 运行时。** 没有多 Agent 编排，这是产品的明确决定（D01），不是遗漏。
- **本机单人使用。** 没有登录、权限隔离和多人存档（D04、D08）。
- **行为评测不测语言质量。** 脚本化模型不会写故事，所以
  `agent-runtime-evaluation.md` 里没有任何关于文笔或连贯性的结论；故事质量由
  `scripts/eval/` 下的脚本单独评测。
- **历史质量报告来自真实模型的旧实验。** 它们记录的是当时那批模型的结果，不能用来
  声称当前代码或当前模型的质量。
- **多进程部署未覆盖。** 幂等占位在多进程下依赖唯一约束，但"下落不明"的判定没有做
  跨进程的存活探测。
- **Agent 的一致性检查只看确定性的两层。** 它不再调用模型，所以看不到语义层面的矛盾；
  故事主流程的仲裁没有变。
- **工具去重只在一次运行内生效。** 跨运行的复用没有做，因为两次运行之间世界可能已经变了。
- **写额度大于 1 目前看不出区别。** 一次写入提议就会结束回合，额度是为"一回合多个提议"预留的。

## 怎么在十分钟里自己看一遍

```bash
python -m pip install -r requirements-api.txt

# 1. 端到端演示（离线、确定性）
python scripts/demo/run_agent_demo.py

# 2. Agent 运行时行为评测（离线、确定性）
python -m tests.evaluation.agent_behaviour_runner

# 3. 架构门禁与平台契约
python -m pytest tests/architecture -q
python -m pytest tests/agent tests/application tests/retrieval tests/api tests/persistence -q
```

