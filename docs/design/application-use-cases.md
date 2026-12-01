# StoryWeaver 应用用例层 ADR

状态：已实施（B3 · 2026-12-01）  
关联：[平台架构决策](agent-platform-architecture.md)、[HTTP/SSE 契约](../api/platform-contract.md)、[架构治理实施计划](architecture-governance-plan.zh.md)

## 决策摘要

HTTP 无关的业务用例从 `apps/api/main.py` 的路由闭包中提取到 `src/application/`。API 层只负责解析请求、调用一个用例、把结果和错误映射成 HTTP。HTTP 契约（路径、状态码、错误体、响应字段）保持不变。

## 模块边界

| 模块 | 负责 | 不负责 |
| --- | --- | --- |
| `apps/api/main.py` | 装配（模型、检索器、存储）、路由、请求上下文、错误码到状态码的映射 | 事务边界、业务规则、世界快照解释 |
| `src/application/sessions.py` | 会话创建与读取、回合提交、run 的 trace 与事件读取 | HTTP、ORM、网络 |
| `src/application/confirmations.py` | 确认的批准、拒绝、过期；世界写入与投影的同一事务 | HTTP、模型调用 |
| `src/application/world.py` | 持久化世界快照与引擎网关之间的转换 | 世界规则、版本策略 |
| `src/application/errors.py` | 与传输无关的业务失败（稳定错误码） | 状态码、响应体 |

依赖方向单向：`apps → src.application → {src.agent, src.engine, src.persistence}`。`src.application` 不导入 FastAPI、SQLAlchemy 或 Qdrant，API 层也不再解释 NetworkX 快照细节。

## 事务边界

- 回合分两个事务：先读会话、世界版本、幂等记录和最近消息，读事务随即结束；模型与工具调用发生在事务之外；再开一个事务写入 run、消息、待确认提案和工具调用审计摘要。
- 确认的批准在一个事务内完成：提案摘要校验、世界写入、版本递增、确认状态、run 状态和会话投影一起提交，任一步失败则整体不落地。
- 外部调用（模型、向量库、解析）不得在写事务内进行。该边界保持不变，并在用例测试中以“模型调用时没有打开的事务”断言。

## 错误契约

业务失败以稳定错误码表达，状态码由传输层统一映射（`apps/api/main.py::ERROR_STATUS`）。

| 错误码 | 状态码 | 触发场景 |
| --- | --- | --- |
| `not_found` | 404 | 会话、run、世界状态或确认不存在 |
| `confirmation_already_acted` | 409 | 确认已处理过 |
| `confirmation_tampered` | 409 | 提案摘要与参数不一致 |
| `world_version_conflict` | 409 | 世界版本不匹配 |
| `retrieval_unavailable` | 503 | 未配置检索服务 |
| `invalid_document_metadata` | 422 | 缺少文档头 |
| `unsupported_media_type` | 415 | 解析器不支持的类型 |
| `document_index_failed` | 422 | 摄取失败 |
| `invalid_retrieval_query` | 422 | 检索参数无法解析 |

框架级错误仍走 `http_error` 与 `validation_error`，响应体字段不变（`code`、`message`、`trace_id`、`details`）。

## 回合快照

回合结果是随 run 一起持久化的快照，包含响应字段与事件。幂等重放直接返回该快照，因此重试与首次返回的响应体一致。响应契约不暴露 `events`，读取事件请用 `/api/v1/runs/{run_id}/events`。

工具调用审计由回合事务写入。批准、拒绝或过期的结果由确认记录持有，回合幂等重放不重复写审计。字段与部署约束见[工具调用审计 ADR](tool-call-audit-confirmation.md)。

## 本次未纳入的范围

- 文档摄取与检索可见性属于 B5，文档路由暂留在 API 层。
- 同 key 不同请求体、进行中副本和失败重试的语义仍待 D05 确认，本次只保证同 key 同请求的重放一致。

## 验证

- 用例测试 `tests/application/`：会话生命周期、回合持久化、幂等重放、确认的批准/拒绝/过期/改参/版本冲突，以及“模型调用时读事务已退出”的断言。
- HTTP 回归 `tests/api/test_api.py`：原有 9 个契约用例全部保留，另加响应字段集合、trace 透传和错误信封三例。
- 平台门禁 `tests/agent tests/application tests/retrieval tests/api tests/persistence` 全部通过。

## 替代方案与不选原因

- 不按资源给每个仓库套一层 service：那只是转发，不隐藏任何复杂性。
- 不把 HTTP 响应模型下沉到 `src/`：响应字段属于 HTTP 契约，应留在 `apps/api/schemas.py`；用例层返回与持久化一致的快照，由 API 校验成响应模型。
- 不在应用层保存状态码：状态码是传输决定，放进领域错误会让 CLI 等其他调用方被 HTTP 语义绑住。
