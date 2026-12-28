# 简历级升级计划（StoryWeaver Agent 平台）

版本：v2 定稿（v1 经 GPT-6.3-astra 评审后修订）
日期：2026-12-28
范围：把已经成立的「单 Agent 运行时 + 平台契约」升级成一个**能直接写进简历、能让面试官在 5 分钟内自己跑起来并相信**的完整项目。

---

## 0.b 执行结果（2026-12-28 定稿后）

本计划已执行完毕，阶段 A–F 的批次全部落地并推送到 `main`。**下面各节保留的是当时的
现状盘点与计划正文，数字属于当时的快照；现在的数字见下面的表。**

| 阶段 | 结果 | 证据 |
| --- | --- | --- |
| A 修协议 | 完成。工具结果带 assistant `tool_calls` 与 `tool_call_id` 回传 | `src/agent/contracts.py::openai_tool_calls` |
| B 预算与配置 | 完成。`AGENT_MAX_STEPS` / `AGENT_TOTAL_TIMEOUT_SECONDS` 可配，装配层校验预算 < 租期；模型设置成组解析 | `apps/api/main.py::build_runtime_budget`、`src/utils/api_client.py::resolve_api_target` |
| C 系统提示 | 完成对照实验后**决定不给**：24 次真实调用，两变体行为完全一致，提示只少调 0.5 次工具但耗时多 35%。留了 `AGENT_RUNTIME_PROMPT` 开关 | [提示契约 ADR](../design/agent-runtime-prompt-contract.md) |
| D 真实模型证据 | 完成。live 模式 fail-closed、真实模型冒烟观测、三模型对照记录 | [真实模型链路观测](../reports/evaluation/live-model-smoke.zh.md) |
| E 简历包装 | 完成。一页项目卡、面试问答、亮点清单、README 门面、MIT LICENSE（Ricky MA） | `docs/project/` |
| F 工程基线 | 完成。CHANGELOG、CONTRIBUTING、SECURITY、`pyproject.toml` | 仓库根目录 |
| 追加：工具预算按风险级别 | 完成。读调用与写提议各有独立额度，额度用完以具名原因 `tool_budget_exhausted` 结束；写额度设为 `0` 即为只读 Agent | [工具预算 ADR](../design/tool-budget-by-risk-level.md) |
| 追加：`.env` 单一读取器 | 完成。`src/utils/env_file.py` 是全仓唯一实现；服务进程读仓库根目录 `.env`，测试进程不继承开发者的提供方配置 | `src/utils/env_file.py`、`tests/utils/test_env_file.py` |
| 追加：知识图谱结构化视图 | 完成。`src/knowledge_graph/visualizer.py` 重写并接进界面侧栏 | `tests/kg/test_visualizer.py` |
| 追加：项目现状全景文档 | 完成。21 项能力台账，每项写明做了什么、为什么、代码位置、验证命令与边界 | `docs/project/current-state.zh.md` |
| 追加：工具成本与调用边界 | 完成。同一次运行内只读调用按参数指纹去重；一致性检查隔离为本地确定性层（**能力削减**，已在 ADR 与 CHANGELOG 写明） | [去重与本地一致性检查 ADR](../design/tool-read-deduplication-and-local-consistency.md) |

**当前数字（2026-12-28）：** 离线回归 **546 passed / 13 skipped**，架构门禁 **10 道**，
行为评测 **13 场景 100% 通过**，CI **7 个作业**，Alembic `0006_sqlite_session_keys`，
`v0.1.0` 标签。

---

## 0. 结论先行

> 本节记录的是**写下这份计划时**（2026-12-28 上午）的状态与判断，保留原样作为决策记录。
> 计划已全部执行完毕，当前状态见 0.b 与 1.4；当前数字见 1.2。

工程底子已经够了：Agent 运行时、回合幂等占位、写权限与人工确认、世界版本、资料可见性单一权威、
10 道架构门禁、450 条离线测试、10 场景行为评测、6 个 CI 作业、端到端演示脚本，都已存在并有验证命令。

**缺的不是功能，是三样东西**：协议正确的真实模型链路、真实模型跑出来的证据、能放进简历的门面。

今天对本地网关（`http://127.0.0.1:3425/v1`，模型 `auto/minimax-m3.1-flash`）实测后，发现三处**代码级问题**，
它们比任何包装工作都更该先修：

| # | 发现 | 证据 | 性质 |
| --- | --- | --- | --- |
| 1 | **工具结果回传不符合 OpenAI 协议**：`runtime.py:128` 只追加 `{"role":"tool","content":...}`，既没有 assistant 的 `tool_calls` 消息，也没有 `tool_call_id` | 源码 | **真 bug**：第二轮模型请求是畸形请求 |
| 2 | **步数与超时预算不可配置**：`max_steps=4`、`total_timeout_seconds=30` 只是构造默认值，API 装配层没有暴露开关 | `runtime.py:51-56`、`apps/api/main.py` | 配置缺口 |
| 3 | **遗留客户端的模型名遮蔽**：`api_client.py` 里 `_model_name()` 优先取 `MIMO_MODEL`（默认 `mimo-v2-flash`），base_url 却回退 `OPENAI_BASE_URL`，两者可能指向不同服务 | `api_client.py:193-225` | 配置边界不清 |

**因此本计划的顺序被评审意见改写了**：
**先修协议 → 再管预算与租期 → 再用对照实验决定要不要加系统提示 → 然后才是真实模型证据与简历包装。**
（v1 计划把"加系统提示"排在第一位，评审指出：在协议修好之前，"模型不终答"的归因并不成立。）

---

## 1. 现状盘点（2026-12-28 实测）

### 1.1 D05 结清时已完成并已推送（`main`，7 个提交，`b33ec74..2d7324b`）

| 批次 | 内容 | 证据 |
| --- | --- | --- |
| D05 核心 | 幂等键在调用模型**之前**被占住：重复请求 202 / 同键异内容 409 / 已完成重放 / 明确失败可同键重试 / 下落不明 409 且不自动重跑 | `src/application/sessions.py`、`docs/design/turn-idempotency-contract.md` |
| 契约文档 | 回合幂等 ADR、平台契约、双语 README、治理计划 B16 | `docs/design/` |
| 演示与评测 | 端到端演示脚本（离线、确定性）、10 场景 Agent 行为评测 + 门禁测试 + 报告 | `scripts/demo/run_agent_demo.py`、`tests/evaluation/agent_behaviour_runner.py` |
| 评审物料 | README 双语重写开头、项目亮点清单（含"可直接写进简历的四条"） | `docs/project/agent-project-highlights.zh.md` |
| CI | 新增 `demo` 作业；`unit` 作业纳入行为评测门禁 | `.github/workflows/ci.yml` |
| 措辞 | 简历措辞与实测数字对齐（450 passed / 13 skipped、10 场景、6 作业） | `2d7324b` |

### 1.2 当前可复现的工程数字

| 指标 | 数值 | 复现命令 |
| --- | --- | --- |
| 离线全量回归 | 546 passed / 13 skipped | `python -m pytest -m "not model and not network" -q` |
| 架构门禁 | 10 道 | `python -m pytest tests/architecture -q` |
| 平台门禁 + 行为评测 | 198 passed / 13 skipped | `python -m pytest tests/agent tests/application tests/retrieval tests/api tests/persistence tests/evaluation/test_agent_behaviour.py -q` |
| 行为评测 | 13 场景 100% 通过，工具选择 100%，写策略 100% | `python -m tests.evaluation.agent_behaviour_runner` |
| CI 作业 | 7 个（unit / demo / legacy / migration / postgres / qdrant / live-canary） | `.github/workflows/ci.yml` |
| 数据库迁移 | Alembic `0006_sqlite_session_keys` | `python -m alembic upgrade head` |
| 真实模型观测 | 3 个模型对照；`auto/glm-5.3-flash` 上 4/4 | `python -m tests.evaluation.agent_live_canary` |
| 提示词对照实验 | 24 次真实调用，两变体行为一致 | `python -m tests.evaluation.agent_prompt_experiment` |
| 端到端演示 | 一条命令，离线且确定 | `python scripts/demo/run_agent_demo.py` |

### 1.3 今天对本地网关的实测结论

| 能力 | 结论 |
| --- | --- |
| `chat.completions` 普通对话 | 可用（约 6.5s，含 reasoning tokens） |
| `tools` + `tool_choice="auto"` | 可用，模型能正确产出函数名与 JSON 参数 |
| `OpenAICompatibleModel` 适配器 | 可用，与直连 SDK 行为一致 |
| 平台回合端到端 | **已跑通**（本节记录的是修协议之前的原始观测）：当时模型连续调用 `query_world_state` / `check_story_consistency`，回合以 `max_steps` 结束，全程没有终答。根因是工具结果回传不符合 OpenAI 协议（缺 assistant `tool_calls` 与 `tool_call_id`），**已在阶段 A 修复**；现在是 `auto/glm-5.3-flash` 上 4/4，见 [真实模型链路观测](../reports/evaluation/live-model-smoke.zh.md) |
| 遗留 `llm_client` | 404：`NotFoundError(status=404)`。根因是模型名与 base_url 来自不同变量组；已在阶段 B 把模型设置改为**成组解析**，地址决定用哪一组，密钥不跨组串 |

### 1.4 D05 结清之后又做了什么（`2d7324b..79fb4af`，27 个提交）

| 组 | 内容 | 证据 |
| --- | --- | --- |
| 升级计划 | 写下这份计划，并逐条记录执行结果 | 本文档 |
| 阶段 A 修协议 | 工具结果带 assistant `tool_calls` 与 `tool_call_id` 回传；**真实模型此前无法完成一个回合** | `src/agent/contracts.py::openai_tool_calls`、`tests/agent/test_tool_message_protocol.py` |
| 阶段 B 预算与配置 | `AGENT_MAX_STEPS` / `AGENT_TOTAL_TIMEOUT_SECONDS` 可配，装配层校验预算 < 租期；模型设置成组解析；live 模式 fail-closed | `apps/api/main.py`、`tests/agent/test_runtime_budget.py`、`tests/utils/test_model_configuration.py` |
| 阶段 C 系统提示 | 24 次真实调用的对照实验后**决定不给**运行时提示，只留 `AGENT_RUNTIME_PROMPT` 开关 | [提示契约 ADR](../design/agent-runtime-prompt-contract.md) |
| 阶段 D 真实模型证据 | live 模式拒绝伪装、真实模型冒烟观测、三个模型的行为差异记录 | [真实模型链路观测](../reports/evaluation/live-model-smoke.zh.md) |
| 阶段 E 简历包装 | 一页项目卡、面试问答、亮点清单、README 门面、MIT LICENSE（Ricky MA） | `docs/project/` |
| 阶段 F 工程基线 | CHANGELOG、CONTRIBUTING、SECURITY、`pyproject.toml` | 仓库根目录 |
| 追加：工具成本与调用边界 | 同一次运行内只读调用按参数指纹去重；一致性检查隔离为本地确定性层（**能力削减**，已在 ADR 与 CHANGELOG 写明） | [去重与本地一致性检查 ADR](../design/tool-read-deduplication-and-local-consistency.md) |
| 追加：工具预算按风险级别 | 读调用与写提议各有独立额度，用完以 `tool_budget_exhausted` 结束 | [工具预算 ADR](../design/tool-budget-by-risk-level.md) |
| 追加：`.env` 单一读取器 | `src/utils/env_file.py` 是全仓唯一实现 | `tests/utils/test_env_file.py` |
| 追加：知识图谱结构化视图 | `src/knowledge_graph/visualizer.py` 重写 | `tests/kg/test_visualizer.py` |
| 追加：项目现状全景文档 | 21 项能力台账 | [项目现状全景](current-state.zh.md) |

### 1.5 事实纠偏（评审指出，避免夸大）

- 工具 schema **已经**通过 `tools` 参数传给模型（`runtime.py:82` 的 `registry.schemas()`）。
  所以"模型不知道有哪些工具"是**错的**；真正缺的是**行为边界**（何时作答、何时停）。
- `MIMO_MODEL` 遮蔽只影响**遗留 api 客户端**（平台 Agent 用的是另一条适配路径）。
  且"必然 404"也不准确——**当目标服务没有这个模型名时**才会 404。
- "项目没有任何真实模型产物"应限定为：**当前平台链路**没有真实模型产物；
  仓库里有历史 MiMo 质量报告，但它属于旧链路，不能用来声称当前平台的质量。
- 架构门禁的真实约束：新增**包**需要登记，**包内文件不必逐个登记**；
  "同一语义只有一份实现"门禁以**三语句**为门槛；**`apps.api` 不得导入 `config`**。

---

## 2. 升级目标与验收口径

### 2.1 面试官 5 分钟要确认的四件事

| 疑问 | 本项目的回答方式 | 验收方式 |
| --- | --- | --- |
| 是自己写的还是套模板？ | 架构决策有 ADR、有门禁、有跨后端一致行为的手写测试 | `docs/design/` 下 9 份契约/架构 ADR + `tests/architecture` 10 道门禁 |
| 真跑得起来吗？ | 一条命令的端到端演示 + CI 绿灯 + 真实模型 live 证据 | `python scripts/demo/run_agent_demo.py` 与 live transcript |
| 接真实模型会退化吗？ | 真实模型冒烟（live canary）+ 步数/预算契约 + 协议回归 | live canary 报告（含模型名与日期） |
| 解决了什么难题？ | 幂等占位、写权限与词表分离、可见性单一权威、有限循环终止原因 | 项目亮点清单 + 面试问答 |

### 2.2 硬性验收口径

```bash
# 1) 离线门禁：只增不减
python -m pytest -m "not model and not network" -q      # >= 450 passed
python -m pytest tests/architecture -q                   # 10 passed
python -m tests.evaluation.agent_behaviour_runner        # 10/10

# 2) 真实模型链路（需凭据与可达网关）
python scripts/demo/run_agent_demo.py --mode live --message "我走进废弃的大厅，看见了什么"
python -m tests.evaluation.agent_live_canary

# 3) 仓库门面检查（缺任何一项都必须以非零码退出）
python -c "import sys,pathlib; need=['CHANGELOG.md','CONTRIBUTING.md','SECURITY.md','pyproject.toml']; missing=[p for p in need if not pathlib.Path(p).exists()]; print('missing:',missing); sys.exit(1 if missing else 0)"
# LICENSE 单独检查：未获用户授权前不纳入本检查
```

**离线 passed 计数不得下降**；所有批次完成后 >= 450。

---

## 3. 阶段 A：修协议（最高优先级，先于一切）

### A-1 让工具结果的回传符合 OpenAI 工具调用协议

**问题**：`runtime.py:128` 只追加 `{"role":"tool","content": result.model_dump_json()}`。
按 OpenAI 规范，工具回合的消息链必须是：
`assistant`（带 `tool_calls`）→ 一个或多个 `tool`（每个带对应 `tool_call_id`）→ 继续对话。
当前实现缺了前两样，**第二轮模型请求是畸形请求**：没有 assistant 的 tool_calls，也没有 tool_call_id。
多数兼容服务会直接 400；今天这个网关宽容地忽略了它，但这不能作为协议正确的证据。

**改动**：

| 位置 | 改动 |
| --- | --- |
| `src/agent/runtime.py` | 执行工具前，把模型的 assistant 消息（含 `tool_calls`，字段名对齐 OpenAI：`id` / `type="function"` / `function.name` / `function.arguments`）追加进消息链；工具结果消息补 `tool_call_id` |
| `src/agent/contracts.py` | 如有必要补一个把 `ModelToolCall` 序列化成 OpenAI 形状的转换函数（放在 `contracts.py`，避免两处各写一份） |
| `tests/agent/test_tool_message_protocol.py`（新增） | 断言：① 第二轮请求的 messages 含 assistant.tool_calls；② 每个 tool 消息的 `tool_call_id` 与对应调用一致；③ 一次多个工具调用时，每个 tool 消息各自带 id；④ 工具失败时同样带 id |
| `tests/evaluation/agent_behaviour_cases.py` | 补一个"模型在收到工具结果后给出终答"的多轮场景，确保行为评测也覆盖第二轮请求 |

**验收**：

1. 新单测全绿，离线全量 >= 450 passed；
2. **真实网关**下连发两次模型请求成功（第二轮返回 200，不是 400）；
3. 10 场景行为评测仍 100%（新增场景后应为 11/11，报告同步更新）。

**风险**：改了消息链会影响脚本化评测里 `FakeAgentModel` 的输入断言 → 逐条对齐，不放宽断言。

---

## 4. 阶段 B：预算、租期与配置边界

### B-1 步数与超时预算可配置（不新增依赖，不破坏门禁）

**问题**：`max_steps=4`、`total_timeout_seconds=30` 只是 `AgentRuntime.__init__` 的默认值，
API 装配层没有开关，部署方无法调整。

**约束**：`architecture_contract.py:90-104` 规定 `apps.api` **不得导入 `config`**，
因此**不能**把这两个变量加进 `config.py` 再让 API 读它。API 沿用它既有的做法：`os.getenv`。

**改动**：

| 位置 | 改动 |
| --- | --- |
| `apps/api/main.py` | 新增 `_read_positive_int("AGENT_MAX_STEPS", default=4, upper=32)` 与 `_read_positive_float("AGENT_TOTAL_TIMEOUT_SECONDS", default=30.0, upper=600.0)`；**非法值直接启动失败并给出明确错误**，不静默回退默认值 |
| `apps/api/main.py` | 装配层把预算注入 `AgentRuntime`；缺省仍是 4 / 30，**行为不变** |
| `src/agent/runtime.py` | 预算耗尽时的错误信息带实际值与上限（如 `max_steps_exhausted: 4/4`），让"为什么没答完"自解释 |
| `src/agent/runtime.py` | 明确语义：`max_steps` = 模型调用次数上限；`max_tool_calls` 默认跟随 `max_steps`（`runtime.py:62`），文档与错误信息都要说清"步数与工具次数是同一个预算的两面" |
| `docs/api/platform-contract.md` | 记录两个环境变量、默认值、取值范围与非法值行为 |
| `tests/agent/test_runtime_budget.py`（新增） | 断言默认 4/30；配置可覆盖；越界与非法值被拒；步数用尽时终止原因与错误码明确 |

**验收**：`AGENT_MAX_STEPS=8 AGENT_TOTAL_TIMEOUT_SECONDS=90` 生效；不设时离线门禁逐字不变。

### B-2 预算必须小于幂等占位租期

**问题**：占位租期默认 **120 秒**（`sessions.py:35` 的 `DEFAULT_RESERVATION_LEASE_SECONDS`）。
如果单回合总预算（模型 + 工具 + 提交）接近或超过租期，租约会在运行途中过期，
此时同键重复请求会被判定为"下落不明"或被新请求接管，**破坏 D05 的"只花一次模型调用"保证**。

**改动**：

| 位置 | 改动 |
| --- | --- |
| `apps/api/main.py` | 启动装配时校验：`总预算 + 提交余量 < 占位租期`，否则**启动失败**并说明原因，而不是运行到一半才发现 |
| `src/application/sessions.py` | 租期与预算的关系写进 docstring；租期常量与预算常量的关系显式化 |
| `docs/design/turn-idempotency-contract.md` | 补一句契约：占位租期必须大于单回合总预算 |
| `tests/application/test_turn_reservation.py`（新增用例） | 断言：预算/租期不满足时，重复请求不会触发第二次模型调用（用越界预算装配验证被拒） |

**验收**：默认 30s 预算 + 余量 < 120s 成立；把预算设到 300s 时装配阶段明确拒绝。

### B-3 修掉遗留客户端的模型名/地址混用

**问题**：`api_client.py:193-225` 分别回退密钥、base_url、模型名，三者可能来自不同变量组，
于是"用 A 的地址 + B 的模型名"，目标服务没有该模型名时必然 404，且错误信息不指向变量。

**改动**（评审否定 v1 的"禁止两个模型名不同"方案，改为**成组解析**）：

| 位置 | 改动 |
| --- | --- |
| `src/utils/api_client.py` | 按客户端**成组**解析配置：`api` 客户端要么全用 `MIMO_*`，要么全回退 `OPENAI_*`；不允许"部分 MIMO + 部分 OPENAI"混搭 |
| `src/utils/api_client.py` | `MIMO_MODEL` 只有在 `MIMO_API_KEY` 或 `MIMO_BASE_URL` 显式配置时才生效；否则用 `OPENAI_MODEL`（修掉默认 `mimo-v2-flash` 造成的静默遮蔽） |
| `src/utils/api_client.py` | 错误信息带上"用了哪组配置"，但**不回显密钥**（沿用现有 `safe_reason` 约定） |
| `tests/utils/test_model_configuration.py`（新增） | 覆盖：只配 OPENAI_* / 只配 MIMO_* / 两者都配但只给 MIMO 密钥 / 两者都给不同值 / 部分配置时不把凭据发往错误地址 |
| `docs/design/model-and-configuration-contract.md` | 记录"成组解析"规则与回退顺序 |

**验收**：只设 `OPENAI_BASE_URL/OPENAI_API_KEY/OPENAI_MODEL` 时，平台与遗留客户端都打到该服务
（今天实测即为此场景）。**该批次独立排期**，不与阶段 A 混在一个提交里。

---

## 5. 阶段 C：系统提示——先做对照实验，再决定要不要

**为什么排在协议修复之后**：工具 schema 已经通过 `tools` 传出，模型知道有哪些工具；
今天"不终答"的现象更可能来自畸形第二轮请求（阶段 A）而不是缺少提示。
在 A 修好之前给提示，等于把功劳记在提示上，实际修的是协议。

**改动**：

| 位置 | 改动 |
| --- | --- |
| `src/agent/prompt.py`（新增） | 构造运行时契约提示：工具清单**由 `ToolRegistry.schemas()` 运行时生成**（提示与 schema 不可能漂移），加三段约束：① 先查后答、拿到足够信息就作答；② 写操作只能走 `update_world_state` 并等待人工确认；③ 资料不足就明说缺什么 |
| `src/application/sessions.py` | 把提示作为 `system` 消息注入（历史消息之前） |
| `src/agent/runtime.py` | 支持 `system_prompt`；`AgentRun` 记录 `prompt_version`，使 trace 能回溯"这次是哪个提示版本" |
| `docs/design/agent-runtime-prompt-contract.md`（新增） | ADR：提示只约束**行为**，不承担业务规则（业务规则仍在工具 schema 与策略层）；与注册表的一致性保障；版本化方式 |
| `tests/agent/test_runtime_prompt.py`（新增） | 断言 system 消息存在、工具名全部出现在提示里、`prompt_version` 被记录、脚本化场景不回归 |
| `tests/evaluation/agent_live_canary.py`（新增，见阶段 D） | 提供 A/B 对照：同一批场景在"有提示/无提示"各跑 3 次，记录终答率、步数、工具调用数 |

**决策规则（写进计划，避免"做了就算"）**：

- 若对照实验显示终答率或步数有明确改善 → 保留提示，写 ADR 记录收益数字；
- 若没有明显改善 → **不合并提示**，只在 ADR 里记录"试过、收益不显著、为什么不留"。
  这条对简历同样有价值：**"我们用对照实验决定不做什么"**本身就是工程判断的证据。

**验收**：无论保留与否，都必须有对照数据落盘；离线门禁 100% 不回归。

---

## 6. 阶段 D：真实模型证据

### D-1 live 模式必须 fail-closed

**问题**：`main.py:83-99` 的 `_build_default_model()` 在缺 SDK 或配置异常时会**回退到 `LocalDemoModel`**。
若 live 模式也允许这个回退，"live 跑通"可能只是回显模型，**证据会失真**。

**改动**：`scripts/demo/run_agent_demo.py` 的 live 模式在装配后检查模型类型；
若拿到的是 `LocalDemoModel` 或配置缺失，**直接报错退出**，并在错误里说明缺哪个环境变量。

### D-2 live transcript 产物

**改动**：

- `scripts/demo/run_agent_demo.py`：live 模式记录完整 transcript（每步工具名、**参数只记字段名不记内容**、耗时、token、终止原因）；
- 产物 `reports/agent_demo_live.json` 属于**本地产物**，不入库；
- 新增 `docs/reports/evaluation/live-model-smoke.zh.md`：记录**一次**真实运行的结果——模型名、网关、日期、步数、终止原因、是否给出终答、观测到的问题；
  明确写"这是一次观测，不是稳定门禁；换模型或网关结果可能不同"。

### D-3 token 计量进入事件流

**问题**：`model.py` 已经拿到 `usage`，但运行时事件里没有 token 数，live 报告也就无法给出成本视角。

**改动**：`src/agent/runtime.py` 在 `model_completed` 事件里记录输入/输出 token；
provider 没返回时写 `absent` 而不是 0；**只记参数字段名不记参数内容**，遵循
`docs/design/tool-call-audit-confirmation.md` 的脱敏约定。

### D-4 live canary（手动触发的观测作业）

**改动**：

- `tests/evaluation/agent_live_canary.py`（**默认不进门禁**）：4~5 个固定场景
  （纯问答 / 查世界 / 写世界需确认 / 越权写被拒 / 工具超时）；
- **按场景分别断言**（评审指出不能一刀切）：
  纯问答→必须终答；写提议→`confirmation` 非空且确认前 `world_version` 不变；
  越权写→被策略拒绝（这是**预期的失败**，不是错误）；工具超时→以 `tool_timeout` 结束（也是预期失败）；
- **CI 现实约束**：托管 runner 访问不到开发机的 `127.0.0.1` 回环地址，
  因此 `live-canary` 只能是 `workflow_dispatch` 手动触发，且需要**可达的网关**；
  没有凭据时必须**明确 skip 并说明原因**，不得伪装成绿灯。

**验收**：本地网关跑通并出报告；离线 CI 作业**零网络依赖**；报告区分"脚本化门禁"与"真实模型观测"。

---

## 7. 阶段 E：简历包装

### E-1 一页项目卡

新增 `docs/project/agent-project-card.zh.md`（一页内）：

1. 一句话定位 + 技术栈；
2. 三条最能打的简历 bullet（每条带**可验证的数字与代码位置**）；
3. 系统架构图（ASCII 或 Mermaid，标出四层边界与数据流）；
4. "一分钟复现"命令块；
5. "不要写进简历的话"（沿用亮点清单的诚实性约束）。

并与 `docs/project/agent-project-highlights.zh.md` 的"四条简历句"统一，避免两份措辞漂移。

### E-2 面试问答

新增 `docs/project/interview-notes.zh.md`，每个设计决策一节：
"设计动机 / 备选方案 / 为什么没选 / 被追问怎么答 / 现在的局限"。覆盖：

1. 为什么在调用模型**之前**占幂等键；
2. 写权限与世界观词表为什么分开；
3. 资料可见性为什么只有一个权威；
4. 有限循环怎么终止、终止原因怎么命名；
5. 下落不明为什么不自动重跑；
6. 脚本化评测的价值与边界；
7. 本机单人和单 Agent 为什么是**产品决定**而不是能力缺失；
8. **我们用对照实验决定不加什么**（阶段 C 的结论，评审要求保留这一条）。

### E-3 README 门面

README（双语）顶部加：CI 徽章、一句话定位、"3 条命令跑通"、一张架构图；
新增"真实模型"小节（如何配变量、如何跑 live 演示与 canary）；
明确**两条路径**（Streamlit 故事玩法 vs FastAPI Agent 平台）；
附**脱敏截图**与评测报告入口。

### E-4 依赖固定与"干净环境 5 分钟复现"

**改动**：给 `requirements-api.txt` 固定关键依赖版本；新增一条命令/脚本，
在**干净虚拟环境**里计时安装并跑完离线演示，让"5 分钟复现"这句话可被验证。

**验收**：全新环境安装 + 离线演示 + 行为评测的耗时被记录在项目卡里（超出 5 分钟就如实写）。

---

## 8. 阶段 F：工程基线（拆成"可直接做"与"需拍板"）

### 8.1 可直接做（低风险、纯增量、不改运行时行为）

| 项 | 内容 |
| --- | --- |
| `CHANGELOG.md` | 按批次整理本次 7 个提交 + 后续批次 |
| `CONTRIBUTING.md` | 环境、门禁命令、提交约定（一个行为一个提交） |
| `SECURITY.md` | 漏洞上报路径与凭据处理约定（与"保护凭据"约束一致） |
| `pyproject.toml` | **只加项目元数据**；**不迁移 `pytest.ini`**（迁移会动 CI 行为） |
| 目录卫生 | `reports/` 下历史一次性产物归档到 `docs/reports/`，或明确标注为历史证据 |

### 8.2 需用户拍板（未确认前不做）

| 项 | 待确认点 |
| --- | --- |
| `LICENSE` | 是否加、版权人署名与年份 |
| git 标签 | 是否打 `v0.2.0-agent-platform` 之类标签（会推到 `origin`） |
| 格式化工具 | 引入 ruff/black 是否会产生大面积改动（建议只加配置不强制） |

**保持不动**：D06（真实数据迁移窗口）、D07（云端模型路线）、D04/D08（多人隔离）继续按既有决策推进。

---

## 9. 执行顺序与提交切分

一个行为一个提交，标题写业务概念（沿用仓库既有风格）：

| # | 提交 | 批次 | 依赖 |
| --- | --- | --- | --- |
| 1 | `Answer the tool results the way the model API expects` | A-1 | — |
| 2 | `Make the step and timeout budget configurable` | B-1 | — |
| 3 | `Keep the run inside the reservation lease` | B-2 | B-1 |
| 4 | `Resolve the model settings as one group` | B-3 | — |
| 5 | `Decide the runtime prompt with a comparison run` | C | A、B |
| 6 | `Refuse to pretend the demo model is a real one` | D-1 | — |
| 7 | `Record a live model transcript` | D-2 | A |
| 8 | `Count the tokens the run spent` | D-3 | — |
| 9 | `Smoke test the runtime against a real model` | D-4 | A、C |
| 10 | `Publish the one page project card` | E-1 | — |
| 11 | `Answer the questions an interviewer asks` | E-2 | 阶段 C 结论 |
| 12 | `Show the platform in the README` | E-3 | D |
| 13 | `Pin the dependencies and time a clean setup` | E-4 | — |
| 14 | `Add the repository baseline files` | F | — |

工作方式：每个批次在独立 worktree 开发 → 复跑离线门禁 → 回到 `main` 快进合并 → 推送。

---

## 10. 风险、边界与明确不做的事

### 10.1 风险

| 风险 | 影响 | 对策 |
| --- | --- | --- |
| 真实模型行为不稳定（同一 prompt 两次结果不同） | live 证据被质疑 | 报告写明"观测"性质；核心结论仍由离线确定性门禁承担 |
| 托管 CI 访问不到本机网关 | live 作业无法在 CI 里跑 | 只做手动触发作业；无凭据明确 skip |
| 改消息链影响既有断言 | 回归 | 脚本化 13 场景必须 100%；逐条对齐断言而非放宽 |
| 触及 `api_client.py` 影响 Streamlit 既有路径 | 破坏线上玩法 | B-3 采用"成组解析"而非"禁止差异"，并加全组合回归测试 |
| 预算/租期配置不当 | 幂等保证被破坏 | B-2 在装配层校验，不满足就启动失败 |
| 包装过度导致失真 | 面试被戳穿 | 沿用"不夸大"清单；每个数字可复现；对照实验结论如实记录（含"不做什么"） |

### 10.2 明确不做

- **不做**多 Agent 编排（D01 已决定为单 Agent 运行时；这是产品决定，不是能力缺失）；
- **不做**登录、权限、多用户隔离（D04/D08 明确延期，本机单人）；
- **不做**把 live canary 变成强制门禁；
- **不做**用真实模型的一次观测替代离线确定性评测；
- **不做**把历史 MiMo 质量报告说成当前平台或当前模型的质量；
- **不做**在协议修好之前就给提示词"记功"；
- **不做**在没有用户确认前添加 LICENSE 署名、打 git 标签或推送远端发布；
- **不做**把网关密钥写进仓库、日志或报告。

---

## 11. 待用户拍板的事项

1. **本轮执行到哪一批次**（建议：阶段 A + B 全部，阶段 D-1/D-2，阶段 E-1；其余下一轮）；
2. **B-3 是否接受"成组解析"**（评审否定了 v1 的"禁止两个模型名不同"）；
3. **LICENSE** 是否加、版权人署名；
4. **是否打 git 标签**（会推送到 `origin`）；
5. 简历里的**目标岗位方向**（Agent / NLP / 后端），用于项目卡措辞取舍。

---

## 12. 附录：live 回合"跑通"的判定标准（按场景区分，不一刀切）

| 场景 | 判定标准 |
| --- | --- |
| 纯问答 | 200，`state=completed`，`termination_reason=final_answer`，`text` 非空 |
| 查询世界 | 200，工具调用成功（`tool_results[].ok=true`），回合以具名原因结束 |
| 写世界 | 200，`confirmation` 非空，**确认前 `world_version` 不变**；确认后版本 +1 |
| 越权写 | 以 `permission_denied` 拒绝，**这是预期结果**，世界不变 |
| 工具超时 | 以 `tool_timeout` 结束，**这是预期结果**，世界不变 |

所有场景共同要求：

1. `GET /api/v1/runs/{run_id}/trace` 可读，事件流与实际工具调用一致；
2. transcript 可落盘并被文档引用；
3. **live 模式没有回退到演示模型**（D-1 的 fail-closed 生效）。

只有满足上述对应项，才允许在文档里写"真实模型跑通"。
