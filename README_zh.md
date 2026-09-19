# StoryWeaver：可控 Agent 运行时的交互式文本冒险引擎

> 最后更新：2026-09-19

**[English](README.md) | [中文](README_zh.md)**

StoryWeaver 保留原有的 Streamlit + NLU/NLG + NetworkX 知识图谱体验，并新增可控、可观测的单 Agent 平台。“多 Agent”仅描述开发计划中的任务编排，不代表产品运行时会引入多 Agent 业务系统。

## 当前升级内容

- 有限 Agent 循环：默认四步模型预算、实际工具调用预算、总时限/模型时限/工具时限、串行调用、安全错误、明确终止原因和结构化运行事件。
- 可注入的 OpenAI-compatible 模型适配器，以及完全离线的 `FakeAgentModel`。
- Tool Registry：稳定 JSON Schema、Pydantic 参数校验、固定权限/重试/超时策略、读写隔离和写前确认。
- `WorldStateGateway`：对旧 NetworkX 图谱提供有界查询、期望版本校验、复制后提交和失败回滚。
- Repository/UoW：内存和 SQLAlchemy 实现覆盖会话、消息、Run、工具调用、世界快照、确认和文档版本；幂等请求与确认状态可跨进程恢复。
- RAG 摄取与检索：确定性解析/切片、`pending → indexing → active/failed/superseded` 版本状态、checksum/config 幂等、world/active 隔离、来源引用、Prompt Injection 拦截和可选确定性 reranker。
- FastAPI：会话、turn、trace、SSE、确认、health/readiness、Lore 文档摄取/列表和按世界检索接口。
- Alembic 迁移至 `0003_document_media_type`，轻量 API 镜像、PostgreSQL/Qdrant Compose 和不下载模型的 CI 检查。

旧 `GameEngine.process_turn()` 与 Streamlit 路径仍可使用。本轮不包含大模型默认打包、OCR/网页抓取、Redis、多 Agent 业务编排、生产 SLA 或未经实测的简历指标。

## 快速开始

### 原有 Streamlit 路径

```bash
python -m venv .venv
# Windows
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
# macOS/Linux：使用 scripts/start/start_project_prod.sh
```

### 轻量 API 离线启动

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn apps.api.main:app --reload --port 8000
```

不设置 `DATABASE_URL` 时，API 使用内存 Repository 和安全的本地 Demo Model。接入真实部署时注入 `OpenAICompatibleModel`、SQLAlchemy UoW 和 retriever。

常用接口：

- `GET /health/live`、`GET /health/ready`
- `POST /api/v1/sessions`
- `POST /api/v1/sessions/{session_id}/turns`，可带 `Idempotency-Key`
- `GET /api/v1/runs/{run_id}/events`、`/trace`
- `POST /api/v1/confirmations/{confirmation_id}/approve` 或 `/reject`
- `POST /api/v1/worlds/{world_id}/documents`，需要 `X-Document-Id` 与 `X-Filename`
- `GET /api/v1/worlds/{world_id}/documents`、`/lore/search?q=...`

### 持久化 API

设置 `DATABASE_URL` 后先运行迁移，再启动 API：

```bash
$env:DATABASE_URL = "sqlite:///./storyweaver.db"  # PowerShell 示例
alembic upgrade head
python -m uvicorn apps.api.main:app --port 8000
```

外部模型/向量调用不会持有数据库事务。世界写入在确认批准时校验 proposal hash 和 expected world version，并且只执行一次。

### Docker Compose

```bash
docker compose up --build
```

Compose 启动 PostgreSQL、Qdrant、Alembic migration job 和 API；数据库、向量数据使用命名卷，API 默认绑定 `127.0.0.1:8000`。密钥通过环境变量提供，不要提交到仓库。

## 架构边界

```text
FastAPI / SSE
      |
Agent Runtime ---- Tool Registry ---- WorldStateGateway ---- legacy KnowledgeGraph
      |                    |
  Model adapter       RAG tools ---- Retriever ---- InMemory or Qdrant
      |
Persistence ports ---- SQLAlchemy models / Alembic
```

KG 回答“当前故事中现在发生了什么”，RAG 回答“静态世界设定依据是什么”。RAG 结果不能直接修改 KG；写操作必须经过 allowlist、proposal hash、版本校验和用户确认。

## 测试与迁移

```bash
# 离线平台门禁
python -m pytest tests/agent tests/retrieval tests/api tests/persistence -q

# 全仓库回归
python -m pytest -q

# 数据库迁移 smoke test
alembic upgrade head
```

核心平台测试使用 fake model/embedding/repository，不访问网络或下载模型。全量测试还覆盖保留的 NLU/NLG/知识图谱路径；其自动生成的评估时间戳不作为发布证据。

## 目录结构

```text
story_maker/
├── apps/api/                  # FastAPI 路由和公开 schema
├── src/agent/                 # 契约、模型适配器、Registry、Runtime、工具
├── src/engine/                # 旧引擎和 WorldStateGateway
├── src/persistence/           # ports、SQLAlchemy 模型、Repository、DB 工厂
├── src/retrieval/             # parser、chunker、embedding、ingestion、检索和安全
├── alembic/                   # 迁移环境和 revision
├── tests/agent/               # Agent 离线契约/runtime 场景
├── tests/retrieval/           # RAG、摄取、reranker、安全测试
├── tests/api/                 # FastAPI/SSE/确认/RAG 测试
├── tests/persistence/         # 内存和 SQLite Repository 测试
├── Dockerfile
├── docker-compose.yml
├── requirements-api.txt       # 轻量 API/runtime 依赖
└── requirements.txt           # 原有 NLU/Streamlit/ML 环境
```

## 升级设计文档

- [Agent 平台架构](docs/design/agent-platform-architecture.md)
- [RAG 架构与 payload 契约](docs/design/rag-architecture.md)
- [HTTP/SSE/trace 契约](docs/api/platform-contract.md)
- [升级前基线](docs/reports/storyweaver-upgrade-baseline-2026-09-19.md)

项目不宣称未经可复现实验支持的吞吐或质量数字。后续 Agent/RAG 评测应保留逐条原始结果、模型版本、配置 fingerprint、commit 和延迟口径。
