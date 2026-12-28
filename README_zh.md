# StoryWeaver

**[English](README.md) | [中文](README_zh.md)**

[![CI](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml/badge.svg)](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

StoryWeaver 是面向本机单人使用的交互式文本冒险项目。用 **Streamlit** 可以直接玩故事，用 **FastAPI** 可以体验独立的单 Agent 运行时并查看每次运行的记录。

```text
    玩家 / 客户端
          │
          ▼
  ┌────────────────┐   解析请求 · 映射错误 · 稳定错误信封
  │    apps/api    │   FastAPI
  └────────────────┘
          │
          ▼
  ┌────────────────┐   会话 · 回合 · 确认用例 · 事务边界
  │ src/application│
  └────────────────┘
          │
          ▼
  ┌────────────────┐   有限循环 · 工具注册表 · 策略 · 审计
  │    src/agent   │
  └────────────────┘
          │
          ▼
  ┌────────────────┐          ┌────────────────┐
  │   src/engine   │          │  src/retrieval │
  │  世界状态(版本) │          │  资料索引(投影) │
  └────────────────┘          └────────────────┘
          │
          ▼
  ┌────────────────┐
  │ src/persistence│  SQLAlchemy · Alembic · 内存 / SQLite / PostgreSQL
  └────────────────┘
```

## 这个项目在证明什么

比故事生成器更值得看的是围绕它的 Agent 运行时。下面的每一项都有书面契约、
可运行的机器门禁和对应的测试：

| 能力 | 具体含义 | 去哪读 |
| --- | --- | --- |
| 有限回合的 Agent 循环 | 模型可以调工具，但是否结束回合由运行时决定，并且会说明原因：`final_answer`、`max_steps`、`unknown_tool`、`model_error`、`tool_timeout` 等 | [Agent 平台架构](docs/design/agent-platform-architecture.md) |
| 写权限与词表分离 | Agent 只能写白名单里的实体和关系类型，且每次写入都要等人确认 | [世界契约与工具依赖边界](docs/design/world-contract-and-tool-boundaries.md) |
| 世界有版本 | 每次写入都带上它依据的世界版本，过期写入被拒绝，而不是默默覆盖 | [持久化结构契约](docs/design/persistence-schema-contract.md) |
| 检索只有一个权威 | 文档表决定什么可见，向量索引只是它的投影 | [资料发布与可见性契约](docs/design/lore-publication-contract.md) |
| 回合幂等 | 幂等键在调用模型之前就被占住，重复请求返回 `202`，不会花掉第二次模型调用 | [回合幂等与占位 ADR](docs/design/turn-idempotency-contract.md) |
| 工具预算按风险级别分配 | 读和写各有自己的额度；额度用完时回合以具名原因 `tool_budget_exhausted` 结束，而不是含糊地说"步数用完" | [工具预算与风险级别 ADR](docs/design/tool-budget-by-risk-level.md) |
| 工具调用不重复、不越界 | 同一个只读问题在一次运行里只执行一次；写工具永不走缓存，且执行后清空缓存；一致性检查只跑本地确定性层 | [只读工具去重与本地一致性检查 ADR](docs/design/tool-read-deduplication-and-local-consistency.md) |
| 预算是配置而不是常数 | 步数、总等待和占位租约都是环境变量；缺省值是实测出来的，不是猜的 | [平台契约](docs/api/platform-contract.md) |
| 行为在离线状态下被测 | 十三个脚本化场景断言调了哪个工具、有没有等人确认、回合以什么理由结束 | [Agent 运行时评测](docs/reports/evaluation/agent-runtime-evaluation.md) |
| 提示词由数据决定 | 二十四次真实调用对照了「有运行时提示」与「没有提示」；提示默认关闭 | [提示词对照实验](docs/reports/evaluation/prompt-experiment.md) |
| 失败有名有姓 | 演示脚本不会把离线模型伪装成真实模型；未预期错误走同一个稳定信封 | [真实模型观测](docs/reports/evaluation/live-model-smoke.zh.md) |
| 运行可观测 | 每个 run 留下事件和脱敏 trace，每次工具尝试都有风险等级和结果的审计 | [HTTP、SSE 与 Trace 契约](docs/api/platform-contract.md) |
| 架构写成代码 | 十道门禁在每次构建时检查依赖方向、框架归属和"同一语义只有一份实现" | [架构门禁与启动入口](docs/design/architecture-gates-and-launcher.md) |

上面每一条主张对应的代码位置和验证命令，见[项目亮点清单](docs/project/agent-project-highlights.zh.md)。想把整个项目一次看完，从[项目现状全景](docs/project/current-state.zh.md)进。

## 现在的数字

| 指标 | 数值 | 怎么复现 |
| --- | --- | --- |
| 离线回归 | 546 passed / 13 skipped | `python -m pytest -m "not model and not network" -q` |
| 架构门禁 | 10 道 | `python -m pytest tests/architecture -q` |
| Agent 行为评测 | 13 场景，100% 通过 | `python -m tests.evaluation.agent_behaviour_runner` |
| 真实模型观测 | 3 个模型，GLM-5.3 上 4/4 | `python -m tests.evaluation.agent_live_canary` |
| 提示词对照实验 | 24 次真实调用，两变体行为一致 | `python -m tests.evaluation.agent_prompt_experiment` |
| 端到端演示 | 一条命令，离线且确定 | `python scripts/demo/run_agent_demo.py` |
| CI 作业 | 7 个（含 PostgreSQL / Qdrant 真实后端） | `.github/workflows/ci.yml` |
| 版本 | `v0.1.0` | `git tag` |

13 个跳过的是需要真实 PostgreSQL、Qdrant 和可选 fastcoref 的用例，CI 里由对应作业覆盖。
行为评测测的是**运行时行为**，不测语言质量——脚本化模型不会写故事。

## 一条命令跑完一个 Agent 会话

演示脚本会走完整条链路——建会话、调用工具、等待确认、写入世界、幂等重放、读取 trace——
全程离线且结果确定：

```bash
python -m pip install -r requirements-api.txt
python scripts/demo/run_agent_demo.py
```

配好模型之后，`--mode live` 会改成发一个真实回合：

```bash
python scripts/demo/run_agent_demo.py --mode live --message "我走进废弃的大厅"
```

### 接一个真实的 OpenAI 兼容服务

平台读取三个环境变量。设了 `OPENAI_BASE_URL` 就问那个地址，问的是 `OPENAI_MODEL` 写的那个模型：

```bash
export OPENAI_BASE_URL=http://127.0.0.1:3425/v1
export OPENAI_API_KEY=<你的密钥>
export OPENAI_MODEL=auto/glm-5.3-flash
```

这三个变量也可以写在仓库根目录的 `.env` 里：**API 服务、演示脚本和真实模型观测都读它**，
已经导出的环境变量优先（导出是对文件的显式覆盖）。容器与编排场景仍然只用进程环境变量。

live 模式**不会退回离线演示模型**：如果提供方建不起来，它会报错退出，而不是伪装成跑通了。

回合预算也可以调。默认值与之前一致，不设就是原行为：

| 变量 | 缺省 | 含义 |
| --- | --- | --- |
| `AGENT_MAX_STEPS` | `4` | 一个回合最多调用模型几次 |
| `AGENT_TOTAL_TIMEOUT_SECONDS` | `180` | 一个回合的模型与工具总预算（秒） |
| `TURN_RESERVATION_LEASE_SECONDS` | `240` | 幂等占位的租期（秒） |
| `AGENT_MAX_READ_TOOL_CALLS` | 与 `AGENT_MAX_STEPS` 相同 | 一个回合最多调几次只读工具 |
| `AGENT_MAX_WRITE_PROPOSALS` | `1` | 一个回合最多产生几个写入提议；设成 `0` 就是只读 Agent |

总预算必须短于占位租期，否则装配时直接拒绝启动——租期在运行途中过期会破坏
"同一个键只花一次模型调用"的保证。完整契约见[平台契约](docs/api/platform-contract.md)。

想看真实模型下的运行时行为，跑一次观测：

```bash
python -m tests.evaluation.agent_live_canary
```

它**不是门禁**，也不进 CI：托管 runner 访问不到本机的服务地址，而且每次运行都要花额度。
最近一次观测记录见[真实模型链路观测](docs/reports/evaluation/live-model-smoke.zh.md)。

## 用 Streamlit 玩故事

选择题材并开始新游戏后，可以点击分支选项，也可以自由输入行动。游戏引擎会理解行动、生成后续剧情，并用 NetworkX 知识图谱记录故事世界里的实体和关系。侧栏支持查看图谱和读取本地存档。界面还提供自动评估指标，可选用模型对故事评分。

在仓库根目录将[环境变量模板](config/.env.example)复制为 `.env`，填入云端模型凭据。模板使用小米 MiMo。接入其他 OpenAI 兼容服务时，把 `MIMO_API_KEY`、`MIMO_BASE_URL` 和 `MIMO_MODEL` 设置为该服务的值。当前游戏主流程使用云端客户端生成内容，`NLG_MODE` 不会切换这条流程。变量优先级见[模型配置说明](docs/design/model-and-configuration-contract.md)。

**Windows（PowerShell）**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

访问 [http://127.0.0.1:7860](http://127.0.0.1:7860)。Streamlit 默认将游戏存档保存在 `saves/`。启动脚本和平台说明见 [Windows 指南](docs/guides/deployment-windows.md)和 [macOS 指南](docs/guides/deployment-macos.md)。

## 体验 FastAPI 演示

使用安装了轻量依赖的 Python 环境。CI 使用 Python 3.11。要运行离线演示，请让启动 API 的终端把 `OPENAI_API_KEY` 设成空值（`export OPENAI_API_KEY=`），并让 `DATABASE_URL` 和 `QDRANT_URL` 未设置。空的进程环境变量优先于 `.env`，所以仓库里放着 `.env` 也不会让演示偷偷跑到真实模型上去。

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn apps.api.main:app --port 8000
```

打开 [Swagger UI](http://127.0.0.1:8000/docs)，用 `POST /api/v1/sessions` 和请求体 `{"genre":"fantasy"}` 创建会话，再通过 `POST /api/v1/sessions/{session_id}/turns` 提交 `{"message":"Explore the ruins"}`。用返回的 `run_id` 查询运行追踪或事件。演示模型会回显行动，内存中的会话数据会随 API 进程退出而清除。

| 配置 | 作用 |
| --- | --- |
| `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL` 和 `OPENAI_MODEL` | 启用 OpenAI 兼容模型，默认模型名是 `gpt-4o-mini`。 |
| `DATABASE_URL` | 在 SQLite 或 PostgreSQL 中保存会话、回合、世界快照、确认记录和资料版本。 |
| `QDRANT_URL`，可选 `QDRANT_COLLECTION` | 启用资料导入和检索。系统用内置的确定性哈希算法生成向量，再存入 Qdrant。默认集合为 `storyweaver_lore`。 |

FastAPI 从进程环境变量读取这些配置，并在启动时读一次仓库根目录的 `.env`（进程环境优先）。Streamlit 从环境变量和仓库根目录的 `.env` 读取设置。

### 将 API 数据保存到本地

在仓库根目录、已安装 `requirements-api.txt` 的环境中执行以下命令，即可初始化一个 SQLite 数据库。在 macOS 或 Linux 下，第一行改用 `export DATABASE_URL="sqlite:///./storyweaver.db"`。使用 PostgreSQL 时，将数据库地址换成对应的 `postgresql+psycopg://…`。

```powershell
$env:DATABASE_URL = "sqlite:///./storyweaver.db"
python -m alembic upgrade head
python -m uvicorn apps.api.main:app --port 8000
```

当前最新的迁移版本是 `0006_sqlite_session_keys`。如需升级已有数据库，请先查阅[持久化结构契约](docs/design/persistence-schema-contract.md)。

### 用 Docker Compose 启动 API

```bash
docker compose up --build
```

Compose 会启动 PostgreSQL、Qdrant、一次性的 Alembic 迁移任务，以及监听 `127.0.0.1:8000` 的 API。数据库和向量索引保存在命名卷中。可提供 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL` 来配置模型。

### 常用 API

| 用途 | 接口 |
| --- | --- |
| 健康与配置状态 | `GET /health/live`、`GET /health/ready`。后者报告选用的数据库后端和检索配置。 |
| 会话与回合 | `POST /api/v1/sessions`、`GET /api/v1/sessions/{session_id}`、`POST /api/v1/sessions/{session_id}/turns`。回合在调用模型之前先占住 `Idempotency-Key`：重复提交返回 `202` 和持有该键的 run，不会触发第二次模型调用；已完成的回合重放已存结果；同一个键配不同内容返回 `409 idempotency_conflict`。 |
| 运行诊断 | `GET /api/v1/runs/{run_id}/trace`、`GET /api/v1/runs/{run_id}/events`。事件接口通过 SSE（服务端发送事件）返回已记录的事件。 |
| 世界变更确认 | `POST /api/v1/confirmations/{confirmation_id}/approve` 或 `/reject`。 |
| 世界设定资料 | `POST /api/v1/worlds/{world_id}/documents`、`GET /api/v1/worlds/{world_id}/documents`、`GET /api/v1/worlds/{world_id}/lore/search?q=...`。上传时直接发送 `text/plain` 或 `text/markdown` 正文，并提供 `X-Document-Id` 和 `X-Filename`。未配置检索时，上传和搜索返回 `503 retrieval_unavailable`。 |

为 API 会话上传设定资料时，将会话 ID 用作世界 ID。请求和事件细节见 [HTTP、SSE 与运行追踪契约](docs/api/platform-contract.md)。

## 项目结构

- **Streamlit 与游戏引擎**。入口为 `app.py`，界面和游戏逻辑位于 `src/ui/`、`src/engine/`、`src/nlu/` 和 `src/nlg/`。
- **FastAPI 与应用服务**。`apps/api/` 和 `src/application/` 处理会话、回合和确认。`src/agent/` 限制运行步数、工具调用次数和耗时。写入世界状态前，需要用户确认，并校验提案摘要和当前世界版本。
- **世界状态与设定资料**。知识图谱记录当前故事的世界状态。检索增强生成（RAG）按世界查找已发布的设定资料并返回来源引用。`src/retrieval/` 负责索引，已发布的资料版本决定哪些内容可被检索。
- **知识图谱可视化**。侧栏的知识图谱是结构化视图：实体类型用颜色和形状区分，节点大小与描边表示重要性，关系按语义配色并用虚线标出低置信度。可按类型过滤、按回合回看世界、搜索实体，点开节点查看描述、状态和全部关系。页面自包含，离线也能打开。详见 [知识图谱结构化展示](docs/design/kg-visualization.md)。
- **API 持久化**。代码位于 `src/persistence/` 和 `alembic/`。运行记录、回合消息、待确认提案和工具调用尝试会在同一个事务中保存。

## 测试与评估

安装 `requirements-api.txt` 后，可以运行离线平台测试和架构检查：

```bash
python -m pytest tests/architecture -q
python -m pytest tests/agent tests/application tests/retrieval tests/api tests/persistence -q
```

如需运行游戏侧的离线检查，在轻量依赖的基础上安装 Streamlit，再执行：

```bash
python -m pytest tests/engine tests/kg tests/test_start_game.py tests/test_state_manager.py tests/test_rerun.py -m "not model and not network" -q
```

CI 也会用独立服务验证 PostgreSQL 和 Qdrant。完整命令和环境变量见 [CI 工作流](.github/workflows/ci.yml)，评测基准见[评测指南](tests/evaluation/README.md)。

Agent 运行时自己的行为单独评测，离线、不依赖网络：

```bash
python -m tests.evaluation.agent_behaviour_runner
```

报告列出十三个场景——工具选择、写权限策略、步数预算、失败原因、幂等键的代价、工具结果的协议回传、
重复的只读查询只执行一次、工具额度用完时以具名原因结束——并写明它不测什么。
见[Agent 运行时行为评测](docs/reports/evaluation/agent-runtime-evaluation.md)。

- [文档索引](docs/README.md)
- [一页项目卡：定位、简历句与复现命令](docs/project/agent-project-card.zh.md)
- [面试问答：每个设计决策的动机、备选方案与局限](docs/project/interview-notes.zh.md)
- [项目亮点清单：每条主张与验证方式](docs/project/agent-project-highlights.zh.md)
- [Agent 运行时行为评测](docs/reports/evaluation/agent-runtime-evaluation.md)
- [真实模型链路观测](docs/reports/evaluation/live-model-smoke.zh.md)
- [Agent 平台架构](docs/design/agent-platform-architecture.md)
- [设定资料发布与检索契约](docs/design/lore-publication-contract.md)
- [架构治理与决策记录](docs/design/architecture-governance-plan.zh.md)

## 许可证

[MIT](LICENSE) · Copyright (c) 2026 Ricky MA
