# StoryWeaver 升级基线（2026-09-19）

本基线对应升级计划 F00，仅记录仓库现状，不把未执行项目标记为通过。

## 仓库与启动

- 分支：`main`
- 基线提交：`e54791c`
- 默认交互入口：`app.py`（Streamlit）
- Windows 启动脚本：`scripts/start/start_project_prod.bat`
- macOS/Linux 启动脚本：`scripts/start/start_project_prod.sh`
- 现有核心路径：`GameEngine.process_turn()` 直接串联 NLU、NLG、KG 更新、冲突处理和选项生成。
- 当前没有 `apps/api/`、持久化 ORM、Alembic 或 Docker Compose 运行栈。

## 现有测试分层

### 可作为轻量回归的测试

- `tests/evaluation/test_metrics_extended.py`
- `tests/evaluation/test_quality_gates.py`
- `tests/evaluation/test_quality_benchmark_schema.py`
- `tests/nlu/` 中不要求外部模型的规则、实体和共指测试
- `tests/kg/` 中图谱、关系归一化和序列化测试
- `tests/engine/test_runtime_session.py`
- `tests/utils/test_api_client_json_repair.py`

这些测试仍需在升级后的 pytest 配置中进一步隔离；本次基线没有修改测试标记。

### 依赖模型、外部服务或特殊环境的测试

- `tests/nlu/test_fastcoref_direct.py`：当前环境未安装 `fastcoref`，收集阶段直接触发 `SystemExit`。
- `tests/nlu/test_coref.py`、`tests/nlu/test_coreference_enhanced.py`：可使用规则 fallback，但安装 fastcoref 时可能加载模型。
- NLU 中依赖 spaCy、Transformers、Torch 的模型路径测试。
- `tests/nlg/`、`tests/integration/`、`scripts/inference/`：可能触发 LLM 客户端或环境配置。
- `tests/evaluation/test_llm_judge.py`：依赖 mock 时可离线；真实评测需要外部 LLM 配置。

基线执行 `python -m pytest --collect-only -q` 的结果：收集到 105 项，因缺失 `fastcoref` 及测试文件主动 `SystemExit` 产生 8 个收集错误；不能将其写成“全量测试通过”。

## 网络与模型依赖

- `src/utils/api_client.py` 使用 OpenAI-compatible API；配置来自 `OPENAI_*` / `MIMO_*`。
- `src/nlg/story_generator.py`、`src/nlg/option_generator.py` 依赖 LLM 客户端。
- `src/nlu/coreference.py` 可尝试 fastcoref；`src/nlu/intent_classifier.py` 使用 Transformers 模型并提供 fallback。
- 本地模型和训练产物位于 `models/`、`training/`；本轮默认 API/Docker 目标不复制大模型。
- 当前没有统一的网络依赖测试隔离标记，也没有 fake model、fake embedding 或 fake clock 的新契约。

## 现有数据与保存格式

- 游戏状态：`src/engine/state.py`，包含故事历史、选项和 KG 快照。
- KG：`src/knowledge_graph/graph.py` 的 `to_dict()` / `from_dict()`，当前 JSON 版本为 `1`，字段包含 `version`、`turn`、`nodes`、`edges`。
- Streamlit 运行时：`src/engine/runtime_session.py`，使用 `runtime_session.json` 保存会话状态。
- KG 快照默认目录：`saves/`；该目录不应进入轻量 API 镜像。

## 已知风险

1. `GameEngine.process_turn()` 会在一个方法内同时生成叙事、更新历史和修改 KG，不能直接作为可重试 Agent 回合函数。
2. 工具调用、确认、幂等、版本锁和跨进程恢复尚不存在。
3. API、PostgreSQL、Qdrant、迁移、SSE 和统一错误协议尚不存在。
4. 全量依赖包含 Torch/Transformers 等重组件，尚未分为轻量运行与可选 ML 环境。
5. 当前全量测试收集不是干净的离线 CI 基线，必须先完成测试隔离再设置质量门禁。

## 本基线未执行的事项

- 未升级依赖。
- 未调用真实云 API、下载模型或修改业务逻辑。
- 未声称任何性能、成功率、生产级或高并发指标。
