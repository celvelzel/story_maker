# StoryWeaver · 一页项目卡

> 面向评审者、面试官和下一位维护者。每一条主张都能在仓库里找到代码位置和验证命令。
> 完整现状（21 项能力的台账）见[项目现状全景](current-state.zh.md)。

## 一句话

带长期世界状态、检索资料库和人工确认闸门的单 Agent 互动叙事系统；
工程重点不是"能生成故事"，而是**让 Agent 的每一次行为都可审计、可重放、可拒绝**。

## 技术栈

Python 3.11+ · FastAPI · Pydantic v2 · SQLAlchemy 2 + Alembic · Qdrant · NetworkX ·
Streamlit · pytest · GitHub Actions

## 六条能写进简历的句子

| # | 句子 | 证据 |
| --- | --- | --- |
| 1 | 设计并实现**有限回合的 Agent 运行时**：带步数、工具额度（按风险级别）与总时长**三层预算**、十二类具名终止原因（`final_answer` / `max_steps` / `tool_budget_exhausted` / `total_timeout` / `unknown_tool` / `invalid_arguments` / `permission_denied` / `tool_timeout` / `model_error` / `tool_error` / `confirmation_rejected` / `confirmation_expired`），并按 OpenAI 工具调用协议回传工具结果，使真实模型在第二轮对话中能正确续写。 | `src/agent/runtime.py`、`src/agent/contracts.py::openai_tool_calls`、`tests/agent/test_tool_message_protocol.py` |
| 2 | 设计**回合幂等占位协议**：幂等键在调用模型*之前*被占住，重复提交返回 `202` 且不产生第二次模型调用，同键异内容返回 `409`，进程被杀导致下落不明时返回 `409 turn_outcome_unknown` 而不自动重跑。 | `src/application/sessions.py`、`docs/design/turn-idempotency-contract.md`、`tests/api/test_turn_idempotency.py` |
| 3 | 建立**机器可执行的架构治理**：10 道门禁把依赖方向、框架归属、跨包私有名、"同一语义只留一份实现"等约定写成 CI 里会失败的测试，离线回归 546 passed / 13 skipped。 | `tests/architecture/architecture_contract.py`、`python -m pytest tests/architecture -q` |
| 4 | 收敛 Agent 的**工具成本与调用边界**：同一次运行里参数相同的只读工具调用只执行一次并复用结果，写操作永不走缓存且执行后清空缓存；一致性检查被隔离为本地确定性层，把工具里一次约 8.2 秒的网络调用降到毫秒级。 | `src/agent/runtime.py`、`src/engine/world_state_service.py`、`docs/design/tool-read-deduplication-and-local-consistency.md` |
| 5 | 用**对照实验决定不做什么**：以 24 次真实调用比较"有运行时提示"与"没有提示"，逐场景看行为正确性完全一致，因此把运行时提示默认关闭、只留显式开关；并把真实模型冒烟做成**观测而非门禁**，明确记录三个模型的行为差异。 | `src/agent/prompt.py`、`tests/evaluation/agent_prompt_experiment.py`、`docs/reports/evaluation/prompt-experiment.md` |
| 6 | 把**工具预算按风险级别分配**：读调用与写提议各有独立额度，额度用尽时以具名终止原因 `tool_budget_exhausted` 结束而非含糊地报"步数用完"；写额度设为 `0` 即可部署一个不能改动世界的只读 Agent，缺省额度与改造前完全一致。 | `src/agent/runtime.py`、`apps/api/main.py::build_tool_budgets`、`docs/design/tool-budget-by-risk-level.md` |

## 系统结构

```
    玩家 / 客户端
          |
          v
  +---------------+   解析请求 · 映射错误 · 稳定错误信封
  |    apps/api   |   (FastAPI)
  +---------------+
          |
          v
  +-------------------+  会话 · 回合 · 确认用例 · 事务边界
  |   src/application |
  +-------------------+
          |
          v
  +-------------------+  有限循环 · 工具注册表 · 策略 · 审计
  |     src/agent    |
  +-------------------+
          |
          v
  +-------------------+          +-------------------+
  |   src/engine     |          |   src/retrieval   |
  |  世界状态（版本） |          |  资料索引（投影）  |
  +-------------------+          +-------------------+
          |
          v
  +-------------------+
  |  src/persistence  |  SQLAlchemy · Alembic · 内存 / SQLite / PostgreSQL
  +-------------------+
```

四层之间只有单向依赖，且这条依赖方向由门禁守着。

## 四条设计决策（详见[项目亮点清单](agent-project-highlights.zh.md)）

1. **幂等键在调用模型之前占住** —— 重复提交从"两次计费 + 误导性 409"变成"零额外开销 + 明确 202"。
2. **写权限与世界词表分离** —— 世界能存什么类型，和 Agent 能写什么类型，是两份名单。
3. **资料可见性只有一个权威** —— 文档表决定什么可见，向量索引只是它的投影。
4. **工具预算按风险级别分配** —— 读和写各有额度，额度用完时以自己的原因结束，而不是共用一个池子。

## 一分钟复现

```bash
python -m pip install -r requirements-api.txt

python scripts/demo/run_agent_demo.py                       # 离线端到端演示
python -m tests.evaluation.agent_behaviour_runner            # 13 场景行为评测
python -m pytest tests/architecture -q                      # 10 道架构门禁
```

接上真实模型再跑一次：

```bash
export OPENAI_BASE_URL=http://127.0.0.1:3425/v1
export OPENAI_API_KEY=<你的密钥>
export OPENAI_MODEL=auto/glm-5.3-flash
python scripts/demo/run_agent_demo.py --mode live --message "I enter the ruined hall"
python -m tests.evaluation.agent_live_canary                # 真实模型冒烟观测
```

## 可复现的工程数字（2026-12-28）

| 指标 | 数值 | 复现命令 |
| --- | --- | --- |
| 离线回归 | 546 passed / 13 skipped | `python -m pytest -m "not model and not network" -q` |
| 架构门禁 | 10 道 | `python -m pytest tests/architecture -q` |
| Agent 行为评测 | 13 场景，100% 通过 | `python -m tests.evaluation.agent_behaviour_runner` |
| 真实模型观测 | 3 个模型，GLM-5.3 上 4/4 | `python -m tests.evaluation.agent_live_canary` |
| 提示词对照实验 | 24 次真实调用，两变体行为一致 | `python -m tests.evaluation.agent_prompt_experiment` |
| CI 作业 | 7 个（含 PostgreSQL / Qdrant 真实后端） | `.github/workflows/ci.yml` |
| 数据库迁移 | Alembic 到 `0006_sqlite_session_keys` | `python -m alembic upgrade head` |

13 个跳过的是需要真实 PostgreSQL、Qdrant 和可选 fastcoref 的用例；CI 里它们由对应作业覆盖。

## 不要写进简历的话

- **没有**多 Agent 编排。这是本机单 Agent 的产品决定（D01），不是能力缺失。
- **没有**登录、权限隔离和多用户存档（D04 / D08 明确延期）。
- **行为评测不测语言质量。** 脚本化模型不会写故事，所以它对文笔、连贯性没有任何结论。
- **历史 MiMo 质量报告不代表当前模型。** 那是旧链路的实验结果。
- **真实模型观测不是门禁。** 它是一次观测，换模型结果就变。
- **提示词默认不给。** 对照实验显示它没有改变任何一次行为结果，所以留了开关而没有默认开启。
- **一致性检查只看确定性的两层。** Agent 工具里的检查不再调用模型，因此看不到语义层面的矛盾；
  故事主流程的仲裁没有变。

## 已知边界

- 幂等占位跨进程接管需要额外的存活探测，本轮不做（D04 决定的本机单进程范围）。
- 多进程下"下落不明"的判断会依赖进程存活；唯一约束仍保证同一时刻只有一行占位。
- 工具去重只在一次运行内生效，且只对只读工具生效；跨运行的复用没有做。
- 写工具当前都会以"等待确认"结束回合，所以"写之后清空缓存"这条目前是防御性代码。
- 写额度大于 1 目前看不出区别：一次写入提议就会结束回合。额度是为"一回合多个提议"预留的。
- 仓库里的 `.env` 会被 API 服务读一次，所以要跑离线演示需要先把 `OPENAI_API_KEY` 设成空值。
