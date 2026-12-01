# StoryWeaver HTTP / SSE / Trace Contract

状态：冻结的升级 ADR（G0）  
日期：2026-09-19

## HTTP 资源

- `POST /api/v1/sessions`：创建会话。
- `GET /api/v1/sessions/{session_id}`：读取会话摘要和世界版本。
- `POST /api/v1/sessions/{session_id}/turns`：提交回合，支持 `Idempotency-Key`。
- `GET /api/v1/runs/{run_id}/events`：SSE 读取 run 事件。
- `GET /api/v1/runs/{run_id}/trace`：读取脱敏 trace。
- `POST /api/v1/confirmations/{confirmation_id}/approve` 与 `/reject`：一次性处理确认。
- `POST /api/v1/worlds/{world_id}/documents`、`GET .../documents`：文档摄取和状态。
- `GET /api/v1/worlds/{world_id}/lore/search?q=...`：只读检索调试接口；world scope 来自路径，不能由检索参数覆盖。
- `GET /health/live`、`GET /health/ready`：存活接口与配置状态接口。当前 `/health/ready` 报告已选择的数据库后端及检索配置，未探测各依赖的实际连通性。

文档上传使用原始请求体，并要求 `X-Document-Id`、`X-Filename` 和 `Content-Type: text/plain|text/markdown`。默认 API 使用内存存储；设置 `DATABASE_URL` 并执行 Alembic 到 head 后启用 SQLAlchemy 持久化。

## 统一错误

```json
{
  "code": "validation_error",
  "message": "Request validation failed",
  "trace_id": "trace_...",
  "details": [{"field": "query", "reason": "too_long"}]
}
```

错误不返回堆栈、Authorization、上游原始异常或完整 Prompt。

## SSE 事件

事件类型固定为：`run_started`、`stage`、`tool_proposed`、`confirmation_required`、`tool_result`、`token`、`completed`、`failed`。当前非流式模型适配器会发出除 `token` 外的运行事件；每个已发出事件包含 `event_id`、`trace_id`、`run_id`、`created_at` 和事件专属 data。读取 SSE 不会重新提交回合；客户端应按 `run_id`/`event_id` 去重。

## Trace

Trace 可串起 API → Agent → RAG/Tool → Persistence；只记录阶段耗时、token、状态、错误分类和安全摘要，不记录完整 Prompt、全文文档、密钥或 Authorization。
