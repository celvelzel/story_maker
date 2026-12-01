# StoryWeaver 架构治理行为基线（2026-12-01）

状态：批次 B0 的执行记录

基线提交：`e81f550`（计划合入 `main` 后的状态）

适用范围：本文件记录的是本次实施起点可复现的测试与环境事实，不宣称生产指标。

## 1. 为什么需要这份基线

治理前，全量 `pytest --collect-only` 会在收集阶段触发 `INTERNALERROR`：
`tests/nlu/test_fastcoref_direct.py` 是脚本形态，模块顶层调用 `sys.exit(1)`，
`fastcoref` 已安装时进入模型创建分支并再次退出，任何一条用例失败都会中止整个会话。
因此在 B0 之前，"全量测试是否通过"这个问题无法被回答。

## 2. 环境矩阵

| 环境 | Python | 关键依赖 | 用途 |
|---|---|---|---|
| 轻量环境（临时 venv，仅 `requirements-api.txt`） | 3.13.5 | fastapi 0.165.0、httpx 0.29.0、pytest 8.4.2、SQLAlchemy 2.1.9、alembic 1.20.1、qdrant-client 1.20.0、networkx 3.7、openai 1.109.1、pydantic 2.14.4、uvicorn 0.55.0 | CI 离线门禁的等价环境 |
| 完整环境（仓库 `.venv`） | 3.13.5 | 上表 + torch 2.11.0、transformers 4.49.0、spacy 3.8.13、streamlit 1.55.0、fastcoref 2.1.6、nltk 3.9.4、pyvis 0.3.2、scikit-learn 1.8.0、pytest 9.0.2 | 传统游戏路径与模型相关用例 |
| CI 声明环境 | 3.11 | `requirements-api.txt` | 本次未在本地执行，属于未验证项 |

两个本地环境都缺少 PostgreSQL 与 Qdrant 服务，相关用例未运行。

## 3. 门禁与结果

| 门禁 | 命令 | 结果 |
|---|---|---|
| 平台离线 | `python -m pytest tests/agent tests/retrieval tests/api tests/persistence -q` | 32 passed（2.17s，完整环境） |
| 传统离线 | `python -m pytest tests/engine tests/evaluation tests/integration tests/kg tests/nlg tests/nlu tests/performance tests/utils tests/test_start_game.py -m "not model and not network and not ui" -q` | 326 passed, 2 skipped（83.18s，轻量环境） |
| 全量（完整环境） | `python -m pytest -m "not model and not network" -q` | 328 passed, 1 deselected（首次运行 1 失败，见 §4） |
| 迁移 | `python -m alembic upgrade head` | 到达 `0003_document_media_type (head)`（轻量环境，SQLite） |

轻量环境的两条跳过是设计内的可选依赖缺失：`fastcoref`（`tests/nlu/test_fastcoref_direct.py`）
与 `streamlit`（`tests/test_rerun.py`）。

## 4. B0 修复的问题

| 问题 | 原因 | 处理 |
|---|---|---|
| 收集阶段 `INTERNALERROR` | `tests/nlu/test_fastcoref_direct.py` 在模块顶层 `sys.exit` | 改为常规用例，缺包时 `importorskip`，并标记 `model` + `network` |
| `tests/test_rerun.py` 无断言 | Streamlit 探针写在测试模块顶层，收集即执行 | 脚本迁到 `tests/rerun_app.py`，改由 `streamlit.testing.v1.AppTest` 驱动，产出 3 条真实断言 |
| 测试运行改写受管报告 | `quality_runner.run()` 固定写入 `tests/evaluation/reports/` | `run()` 增加 `report_dir` 参数，测试改用 `tmp_path`，命令行默认行为不变 |
| 遗留产物 | `tests/nlu/test_output.txt` 是 2026-03-31 的一次手动运行日志，无引用者 | 删除 |
| 传统路径没有 CI 门禁 | CI 只跑平台四组 | 新增 `legacy` 作业，用同一份 `requirements-api.txt` 跑传统离线用例 |

`AppTest` 默认 3 秒超时在全套件负载下不稳定（首次全量运行为 1 失败 328 通过）。
`tests/test_rerun.py` 现显式使用 30 秒超时；单独运行与全量运行均通过。

## 5. 环境相关发现

Windows 上 `asyncio` 默认使用 `ProactorEventLoop`，其自管道依赖 `socket.socketpair()`；
CPython 在 Windows 上以回环 TCP 实现该函数。在阻断回环连接的环境中，
任何 `FastAPI TestClient` 用例都会在自管道构造时静默挂起，而不是报错。
本次即以该现象定位，随后在允许回环的环境复跑通过。结论：

- 该现象属于运行环境限制，不是 StoryWeaver 的缺陷。
- 本地验证 API 用例必须允许回环 socket；受限沙箱内应改跑不依赖 `TestClient` 的门禁。
- CI 使用 ubuntu-latest，原生提供 `socketpair`，不受此限制。

## 6. 本基线未覆盖

- Python 3.11 与 CI 作业定义未在本地执行。
- PostgreSQL 与 Qdrant 的真实服务验收未执行；`docker compose` 未启动。
- 需要下载权重的 `fastcoref` 模型用例未执行（标记为 `model` + `network`）。
- 真实 LLM 调用、真实故事质量与延迟指标未执行。
- Streamlit 端到端交互仅由 `AppTest` 覆盖，未做浏览器人工验收。

## 7. 后续门禁约定

- 离线门禁不得包含 `model`、`network`、`ui`、`integration` 标记的用例。
- 任何用例都不得在模块顶层退出进程或启动交互式界面。
- 用例不得写入受管目录；生成物一律进入 `tmp_path`。
- 每个治理批次提交前，至少运行本批次涉及的最近门禁；涉及持久化或向量适配器的批次另行运行真实后端。
