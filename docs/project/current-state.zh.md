# StoryWeaver 项目现状全景

> 基线：HEAD `79fb4af`，标签 `v0.1.0`，审计日期 2026-12-28。
> 这份文档回答三个问题：**现在项目到底是什么**、**有什么能力**、**每条能力怎么当场验证**。
> 它不是路线图（路线图见 [简历级升级计划](resume-upgrade-plan.zh.md)），也不是简历话术（话术见 [项目亮点清单](agent-project-highlights.zh.md)）。

---

## 0. 一句话定位

**带长期世界状态、设定资料库和人工确认闸门的单 Agent 互动叙事平台。**

工程重点不是"能生成故事"，而是**让 Agent 的每一次行为都可审计、可重放、可拒绝**。

两条链路并存，职责不同：

| 链路 | 入口 | 定位 | 状态 |
| --- | --- | --- | --- |
| 原版叙事应用 | `app.py`（Streamlit） | 直接调用 `GameEngine`，串联共指消解 → 意图分类 → 实体/情绪识别 → 故事生成 → 图谱更新 → 冲突检测/仲裁 → 选项与可视化 | 保留，是课程项目的完整形态 |
| Agent 平台 | `apps/api/main.py`（FastAPI） | 有限 `AgentRuntime` + 固定 Tool Registry + 提案/确认闭环 | 本轮工程化升级的主体 |

两条链路复用部分图谱与检测组件，但**存储与生命周期各自独立**：Streamlit 尚未自动迁移到 Agent API，也未与其数据库会话自动同步。面试时必须分两条讲。

---

## 1. 能力台账

每条都写四件事：**做了什么** → **为什么** → **证据在哪** → **边界是什么**。
按主题分六组，共 21 项。

### A. 运行时与预算

#### A1. 有限回合循环 + 具名终止原因

- **做了什么**：回合是有限循环；结束时必须给出原因，共 12 种：`final_answer`、`max_steps`、`tool_budget_exhausted`、`total_timeout`、`model_error`、`unknown_tool`、`invalid_arguments`、`permission_denied`、`tool_timeout`、`tool_error`、`confirmation_rejected`、`confirmation_expired`。
- **为什么**：Agent 循环最常见的失败不是崩溃，是**不停**，而且"停得不知道为什么"。具名原因让"预算耗尽""模型失败""工具超时"这三件事在日志和 API 响应里不再混成同一句话。
- **证据**：`src/agent/contracts.py::TerminationReason`、`src/agent/runtime.py`；行为评测 13 个场景**逐一覆盖每一种**终止原因。
- **边界**：只覆盖 Agent 链路；原版 `GameEngine` 没有这套终止语义。

#### A2. 回合预算可配置

- **做了什么**：`AGENT_MAX_STEPS`（缺省 4）、`AGENT_TOTAL_TIMEOUT_SECONDS`（缺省 180）、`TURN_RESERVATION_LEASE_SECONDS`（缺省 240）。
- **为什么**：实测一个带 reasoning 的真实模型跑完一轮要 97 秒，早期固定的 30 秒预算会在模型答完前就以 `total_timeout` 结束。预算必须是可配的，而不是写死的。
- **证据**：`apps/api/main.py`、`src/agent/runtime.py`；`tests/agent/test_runtime_budget.py`、`tests/api/test_run_budget.py`。
- **边界**：只限制控制流与用户等待；**没有 token 预算**，也没有协作式取消（超时后上游请求可能继续跑）。

#### A3. 工具预算按风险级别分配

- **做了什么**：读调用与写提议**各有额度**，执行前检查；额度用完以新具名原因 `tool_budget_exhausted` 结束，错误里带 `risk_level` / `budget` / `spent`。环境变量 `AGENT_MAX_READ_TOOL_CALLS`（缺省跟随步数）、`AGENT_MAX_WRITE_PROPOSALS`（缺省 1）。
- **为什么**：读回答问题、不改变世界；写提出一个对世界的改动、而且要等人确认。两者不是一回事，不该共用一个池子。写额度设为 `0` 就是部署一个**不能改动世界的只读 Agent**。
- **证据**：`src/agent/runtime.py`、`apps/api/main.py::build_tool_budgets`；`tests/agent/test_runtime_budget.py` 7 例；行为评测场景 `the_tool_budget_is_spent_with_a_reason_of_its_own`。
- **边界**：写额度大于 1 目前看不出区别（一次写入提议就会结束回合），是为"一回合多个提议"预留的；额度不跨回合累计；读额度数的是**调用次数**（缓存命中的重复读照样计数）——去重省的是代价，额度管的是次数。

#### A4. 只读工具去重（运行内）

- **做了什么**：同一次运行里，**参数相同的只读调用只执行一次**。键是"工具名 + 参数的规范化 JSON"（键排序）。命中时复用结果，并把 `tool_call_id` **重新绑定**到本次调用。写工具**永不走缓存**，执行后清空缓存。
- **为什么**：模型经常把同一个问题问两遍，尤其是"这个世界里有什么"。这在真实模型上既是延迟也是钱。去重做在**运行时**而不是靠提示词劝模型——提示是建议，运行时是事实。
- **证据**：`src/agent/runtime.py`；`tests/agent/test_read_deduplication.py` 7 例；行为评测场景 `the_same_read_is_executed_once`。
- **边界**：只在**一次运行内**生效（两次运行之间世界可能已经变了）；只对只读工具生效；"写后清空缓存"目前是防御性代码（写工具当前都会以"等待确认"结束回合）。

#### A5. 工具回传协议修复（真实 bug）

- **做了什么**：运行时在第一次工具执行之前把 assistant turn（含完整 `tool_calls`）加进消息链，每个 tool 消息带上它回答的那次调用的 `tool_call_id`。
- **为什么**：这是**真 bug，不是设计选择**。原实现只追加 `{"role":"tool","content":...}`，多数 OpenAI 兼容服务直接返回 400——也就是说**真实模型此前无法完成一个回合**。
- **证据**：`src/agent/model.py`、`src/agent/runtime.py`、`src/agent/contracts.py`；`tests/agent/test_tool_message_protocol.py` 5 例；行为评测场景 `the_tool_result_is_answered_to_the_model`。
- **边界**：修复前真实模型是以 `max_steps` 结束、没有终答；这条值得讲，因为它说明"接上真实模型"这一步本身就会暴露协议层面的错误。

### B. 安全与一致性

#### B1. 写权限与世界词表分离

- **做了什么**："世界能存哪些实体类型"和"Agent 能写哪些类型"是**两份名单**。写工具只接受白名单里的类型，其余在工具层被拒并留下审计记录。
- **为什么**：世界词表要覆盖原版叙事的全部实体（龙、门、场景……），但 Agent 不该有权改所有东西。
- **证据**：`src/agent/tools/world_tools.py`、`src/agent/policies.py`；行为评测场景 `write_outside_the_allowlist_is_refused`。
- **边界**：是固定名单，不是身份认证或 RBAC。

#### B2. 人工确认闸门

- **做了什么**：写工具只产生**提案**。提案绑定规范化参数的 SHA-256、世界版本、session/run/call 和 10 分钟有效期；用户批准后服务器**重新读取快照并校验版本**再提交，一次性处理确认。
- **为什么**：模型生成的是候选意图，不能自行拥有修改共享世界的权限。提案绑定世界版本，是为了防止"用户阅读期间世界被推进了，旧提案覆盖新状态"。
- **证据**：`src/agent/tools/world_tools.py`、`src/application/confirmations.py`；`src/agent/contracts.py::proposal_digest`；行为评测场景 `write_waits_for_confirmation` / `rejected_write_changes_nothing` / `stale_world_version_is_refused`；`tests/api/test_api.py::test_api_rejects_a_tampered_confirmation`。
- **边界**：SHA-256 是**完整性检查，不是身份签名**，也不替代用户授权；过期在处理确认请求时检查，没有自动过期调度器；工具参数里的 `idempotency_key` 尚未用于 approve 的去重判断。

#### B3. 回合幂等占位协议（D05 结清）

- **做了什么**：幂等键在**调用模型之前**就被占住。重复请求返回 `202` 和持有该键的 run（不产生第二次模型调用）；同键不同内容返回 `409 idempotency_conflict`；上一次尝试下落不明（进程被杀）时返回 `409 turn_outcome_unknown`，**不自动重跑**；已完成则重放已存结果；已知失败可用同键重试。
- **为什么**：常见做法是"先跑、跑完再写库、撞唯一约束就报冲突"——那样重复提交**已经花掉一次模型调用**，客户端还拿到"你失败了"这种误导信息。
- **证据**：`src/application/sessions.py`（`_reserve` / `_inspect` / `_take_over` / `_release` / `_lease_expired`）、`src/application/errors.py::TurnInProgress`；`tests/application/test_turn_reservation.py`、`tests/api/test_turn_idempotency.py`；行为评测场景 `one_key_costs_one_model_call`。
- **边界**：两个新字段存在既有 `payload` JSON 内，**无迁移**；跨进程接管需要额外的存活探测，本轮不做（本机单进程是产品决定 D04）；租约在应用层缺省 120 秒，API 层可用 `TURN_RESERVATION_LEASE_SECONDS` 覆盖为 240 秒。

#### B4. 一致性检查本地化（⚠️ 能力削减）

- **做了什么**：`ConflictDetector.check_all()` 新增 `include_llm` 开关（默认 `True`，**故事主流程行为完全不变**）；Agent 的工具走 `include_llm=False`，只跑规则层和时间层，返回值里给出 `checked_layers`；工具描述同步改写，让模型从工具清单里就知道这个工具不联网。
- **为什么**：`check_story_consistency` 原本调用故事主流程的冲突检测，而它会跑三层：规则层、时间层、**LLM 层**。LLM 层用的是另一个客户端、另一套配置、另一个超时——一次便宜的本地读因此变成工具里一次约 8.2 秒的网络调用，而且工具回答的是另一个模型的问题。
- **证据**：`src/engine/world_state_service.py`、`src/knowledge_graph/conflict_detector.py`；`tests/engine/test_consistency_layers.py` 4 例。
- **边界（必须诚实说明）**：这是**能力削减**——Agent 工具里的检查**看不到 LLM 层的语义矛盾了**，只能看到确定性的互斥关系和时序矛盾。故事主流程的仲裁没有变。这条写在 ADR、CHANGELOG、项目卡和面试问答里，**不要说成"优化"**。

#### B5. 统一错误信封

- **做了什么**：未预期错误也走统一信封，不回显内部原因；`turn_outcome_unknown` → 409，`internal_error` → 500。
- **证据**：`apps/api/main.py`；`tests/api/test_turn_idempotency.py::test_an_unexpected_failure_uses_the_stable_error_envelope`。

### C. 可观测与评估

#### C1. Agent 行为评测（13 场景，离线可复现）

- **做了什么**：脚本化模型 + 固定场景集，断言**运行时行为**（调了哪个工具、是否等人确认、回合以什么理由结束、花了几次模型调用）。13 个场景**逐一覆盖 12 种终止原因**以及去重、预算、幂等等关键代价。
- **为什么**：行为评测是**门禁**，真实模型观测不是。前者必须永远绿。
- **证据**：`tests/evaluation/agent_behaviour_cases.py` / `agent_behaviour_runner.py`；报告 `docs/reports/evaluation/agent-runtime-evaluation.md`（写明它**不测什么**）。
- **边界（重要）**：**不测语言质量**——脚本化模型不会写故事。

#### C2. 端到端演示脚本

- **做了什么**：`scripts/demo/run_agent_demo.py` 走完整条链路——建会话、调用工具、等待确认、写入世界、幂等重放、读取 trace。`--mode scripted`（离线、确定性）与 `--mode live`（真实模型）。
- **为什么**：一个命令就能看到整条链路，不需要读代码。
- **证据**：`scripts/demo/run_agent_demo.py`；CI 的 `demo` 作业每次构建都跑它。
- **边界**：live 模式**不会退回离线演示模型**——提供方建不起来就报错退出，而不是伪装成跑通了。

#### C3. 机器可执行的架构门禁（10 道）

- **做了什么**：`tests/architecture/architecture_contract.py` 是唯一权威，`tests/architecture/test_architecture_rules.py` 十道门禁逐条检查：包清单完整、无导入环、只导入契约允许的包、框架归属、领域不反向依赖边界、禁止依赖、跨包不用私有名、没有游离模块、**同一语义不实现两次**、嵌套检出不被当成第二份实现。
- **为什么**：口头约定会腐化。把"依赖只能单向"写成文档，过几个月就没人看了；写成测试，违反就是 CI 红灯。
- **证据**：`python -m pytest tests/architecture -q` → 10 passed；**反向实验**（故意注入违规）门禁会报错。
- **边界**：门禁以"逐字相同且 ≥3 条语句"为重复实现门槛；`scripts/` 不豁免该门禁。

#### C4. 真实模型冒烟观测 + 提示词对照实验

- **做了什么**：
  - 冒烟观测脚本 `tests/evaluation/agent_live_canary.py`，在 3 个模型上跑 4 个场景，记录行为差异。
  - 提示词对照实验 `tests/evaluation/agent_prompt_experiment.py`：3 场景 × 4 次 × 2 变体 = **24 次真实调用**，比较"有运行时提示"与"无运行时提示"的终答率、到达确认率、平均步数、平均工具调用和耗时。
- **结果**：逐场景看**行为正确性完全一样**；唯一差别是提示让模型少调 0.5 次工具，代价是每次调用多一段输入 token、实测总耗时反而多 35%。因此**运行时提示默认关闭**，只留显式开关 `AGENT_RUNTIME_PROMPT=on`。
- **证据**：`docs/reports/evaluation/live-model-smoke.zh.md`、`docs/reports/evaluation/prompt-experiment.md`；`docs/design/agent-runtime-prompt-contract.md`。
- **边界（诚实说明）**：真实模型观测是**观测不是门禁**——托管 runner 访问不到开发机的回环地址，只能靠 `workflow_dispatch` 手动触发；换模型结论就变（`auto/minimax-m3.1-flash` 2/4、`auto/deepseek-v4.1-flash` 2/4、`auto/glm-5.3-flash` 4/4）。这正是运行时要有步数预算、且预算耗尽必须报出具名原因的原因。**"提示词没用"不是结论，"在这个模型上没必要"才是。**

#### C5. 工具调用审计

- **做了什么**：每次工具尝试都记录**风险等级、结果、耗时**，写工具的尝试与失败也留痕。
- **证据**：`src/application/audit.py`、`src/persistence/repositories.py`；行为评测的 `audit_calls` 断言。

### D. 装配与配置

#### D1. `.env` 读取收敛到唯一实现

- **做了什么**：`src/utils/env_file.py` 提供 `project_env_file()` + `load_env_file()`，是全仓**唯一实现**。`apps/api/main.py` 的 `create_app(env_file=...)` 用 **PEP 562 惰性构建**：服务进程读仓库根目录 `.env`，**测试进程不继承**开发者的提供方配置。演示脚本与真实模型观测脚本共用同一个读取器。
- **为什么**：此前只有 Streamlit 入口读 `.env`，FastAPI 路径和演示脚本必须先手工导出——很容易踩坑，也容易让"我以为配置生效了"。
- **证据**：`src/utils/env_file.py`；`tests/utils/test_env_file.py` 9 例；`tests/demo/test_env_file.py`。
- **边界**：**已经导出的环境变量优先**（导出是对文件的显式覆盖）；容器与编排场景仍然只用进程环境变量。

#### D2. 模型配置成组解析

- **做了什么**：`src/utils/api_client.py` 按**组**解析模型设置——地址决定用哪一组，密钥不跨组串。
- **为什么**：混合路由下最容易出的错就是"拿 A 组的密钥去调 B 组的地址"。
- **证据**：`tests/utils/test_model_configuration.py`、`tests/utils/test_failure_reporting.py`。

#### D3. 拒绝伪装真实模型

- **做了什么**：live 模式在提供方不可用时**拒绝**返回离线演示模型的结果。
- **为什么**：一个会假装成功的观测脚本，比没有观测脚本更糟。
- **证据**：`tests/api/test_live_model_contract.py`、`tests/evaluation/agent_live_canary.py`。

### E. 呈现层与材料

#### E1. 知识图谱结构化视图

- **做了什么**：`src/knowledge_graph/visualizer.py` 重写为结构化视图，界面侧栏接过去。
- **证据**：`tests/kg/test_visualizer.py`。

#### E2. 面向面试者的材料

| 文档 | 用途 |
| --- | --- |
| [一页项目卡](agent-project-card.zh.md) | 定位、简历句、复现命令、已知边界 |
| [项目亮点清单](agent-project-highlights.zh.md) | 每条主张的代码位置与验证方式 |
| [面试问答](interview-notes.zh.md) | 每个设计决策的动机、备选方案与局限 |
| [简历级升级计划](resume-upgrade-plan.zh.md) | 从"能跑"到"简历级"的批次与验收标准 |
| [本文档](current-state.zh.md) | 现状全景台账（你正在读的） |

#### E3. 仓库基线文件

`LICENSE`（MIT，署名 Ricky MA）、`CONTRIBUTING.md`、`SECURITY.md`、`pyproject.toml`、`CHANGELOG.md`。

### F. 架构治理（B0–B21）

2026-12-01 起执行的 21 个迁移批次，已全部并入 `main`：

- 依赖方向归位、用例层与 HTTP 解耦、UoW 暴露、确认提案绑定规范摘要、幂等键收敛到会话作用域、后端统一事务与冲突契约、文档表成为可见性唯一权威、世界词表与写权限分离、图与界面边界、可执行架构门禁、去重实现收敛、启动器收敛……
- 每批都有对应的门禁、迁移或回归用例；批次记录见 `docs/design/architecture-governance-plan.zh.md`。

---

## 2. 验证与数字

| 指标 | 数值 | 怎么复现 |
| --- | --- | --- |
| 离线回归 | **546 passed / 13 skipped** | `python -m pytest -m "not model and not network" -q` |
| 架构门禁 | **10 道** | `python -m pytest tests/architecture -q` |
| Agent 行为评测 | **13 场景，100% 通过** | `python -m tests.evaluation.agent_behaviour_runner` |
| 真实模型观测 | 3 个模型；`auto/glm-5.3-flash` 上 **4/4** | `python -m tests.evaluation.agent_live_canary` |
| 提示词对照实验 | **24 次真实调用**，两变体行为一致 | `python -m tests.evaluation.agent_prompt_experiment` |
| CI 作业 | **7 个**（含真实 PostgreSQL 16 / Qdrant 1.12.5） | `.github/workflows/ci.yml` |
| 数据库迁移 | Alembic 到 `0006_sqlite_session_keys` | `python -m alembic upgrade head` |
| 端到端演示 | 一条命令跑通 | `python scripts/demo/run_agent_demo.py` |
| 版本 | `v0.1.0` | `git tag` |

13 个跳过的是需要真实 PostgreSQL、Qdrant 和可选 fastcoref 的用例，CI 里由对应作业覆盖。

---

## 3. 明确不做的事（说的时候按"决定"讲，不要按"没做"讲）

| 事项 | 性质 | 出处 |
| --- | --- | --- |
| 没有多 Agent 编排 | **产品决定**：本机单人单 Agent | D01 |
| 没有登录、权限隔离、多用户存档 | **明确延期**：本机单人使用 | D04 / D08 |
| 没有 MCP、Redis/Celery、实时 token 流、运行中 checkpoint、生产 SLA | 工程边界 | — |
| 行为评测不能证明文笔 | 测量边界 | 见 C1 |
| Agent 工具的一致性检查看不到 LLM 层语义矛盾 | **能力削减**（B4） | 见 B4 |
| 幂等键跨进程接管未实现 | 本机单进程范围 | 见 B3 |
| 真实模型观测不进 CI 门禁 | 托管 runner 访问不到回环地址 | 见 C4 |

---

## 4. 十分钟自己看一遍

```bash
# 1. 端到端演示（离线、确定性）
python scripts/demo/run_agent_demo.py

# 2. Agent 运行时行为评测（离线、确定性）
python -m tests.evaluation.agent_behaviour_runner

# 3. 架构门禁与平台契约
python -m pytest tests/architecture tests/api -q

# 4. 全量离线回归
python -m pytest -m "not model and not network" -q
```

全部数字都能当场跑出来。
