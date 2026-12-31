# 在本机运行 StoryWeaver API

[返回首页](../../README_zh.md) · [English](local-api.md)

在仓库根目录使用已安装 [API 依赖](../../requirements-api.txt) 的 Python 3.11 虚拟环境。切换启动方式前，先按 Ctrl+C 停止占用 8000 端口的服务。

## 用回显模型试接口

这条命令只在子进程中清空模型密钥、数据库地址和向量库地址。即使根目录已有 `.env`，也可以使用内存会话。

```bash
python -c "import os, uvicorn; os.environ.update(OPENAI_API_KEY='', DATABASE_URL='', QDRANT_URL=''); uvicorn.run('apps.api.main:app', host='127.0.0.1', port=8000)"
```

打开 [Swagger UI](http://127.0.0.1:8000/docs)，用 `POST /api/v1/sessions` 和请求体 `{"genre":"fantasy"}` 创建会话，再通过 `POST /api/v1/sessions/{session_id}/turns` 提交 `{"message":"Explore the ruins"}`。用返回的 `run_id` 查询运行追踪或事件。演示模型会回显行动，内存中的会话数据会随 API 进程退出而清除。

## 接入模型和存储

| 配置 | 作用 |
| --- | --- |
| `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL` 和 `OPENAI_MODEL` | 启用 OpenAI 兼容模型，默认模型名是 `gpt-4o-mini`。 |
| `DATABASE_URL` | 在 SQLite 或 PostgreSQL 中保存会话、回合、世界快照、确认记录和资料版本。 |
| `QDRANT_URL`，可选 `QDRANT_COLLECTION` | 启用资料导入和检索。系统用内置的确定性哈希算法生成向量，再存入 Qdrant。默认集合为 `storyweaver_lore`。 |

FastAPI 从进程环境变量读取这些配置，并在启动时读一次仓库根目录的 `.env`（进程环境优先）。Streamlit 从环境变量和仓库根目录的 `.env` 读取设置。

### 发送一个真实回合

配置好 `OPENAI_*` 后直接运行脚本，无需启动服务器。消息会发给提供方，可能产生费用。若只能构建回显模型，脚本会报错退出。

```bash
python scripts/demo/run_agent_demo.py --mode live --message "I enter the ruined hall"
```

### 将 API 数据保存到本地

在仓库根目录、已安装 `requirements-api.txt` 的环境中执行以下命令，即可初始化一个 SQLite 数据库。在 macOS 或 Linux 下，第一行改用 `export DATABASE_URL="sqlite:///./storyweaver.db"`。使用 PostgreSQL 时，将数据库地址换成对应的 `postgresql+psycopg://…`。

```powershell
$env:DATABASE_URL = "sqlite:///./storyweaver.db"
python -m alembic upgrade head
python -m uvicorn apps.api.main:app --port 8000
```

如需升级已有数据库，请先查阅[持久化结构契约](../design/persistence-schema-contract.md)。

### 用 Docker Compose 启动 API

```bash
docker compose up --build
```

Compose 会启动 PostgreSQL、Qdrant、一次性的 Alembic 迁移任务，以及监听 `127.0.0.1:8000` 的 API。数据库和向量索引保存在命名卷中。可提供 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL` 来配置模型。

## 查询设定与排查错误

用会话 ID 作为世界 ID。配置 Qdrant 后可上传纯文本或 Markdown，按世界搜索已发布的资料。未配置时，上传和搜索返回 `503 retrieval_unavailable`。`/health/ready` 只报告配置，不能证明后端可连接。

[请求头、事件和预算](../api/platform-contract.md) · [重试与结果未知](../design/turn-idempotency-contract.md) · [资料发布](../design/lore-publication-contract.md)
