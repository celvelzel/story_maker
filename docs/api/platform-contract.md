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

## 回合的幂等语义

带 `Idempotency-Key` 的回合在调用模型之前先占住这个键，因此同一个键不会触发第二次模型调用。完整契约见[回合幂等与占位 ADR](../design/turn-idempotency-contract.md)。

| 情况 | 状态码 | 响应 |
| --- | --- | --- |
| 回合完成 | 200 | 回合快照（`run_id`、`trace_id`、`state`、`text` 等） |
| 同一个键的请求仍在处理 | 202 | `run_id`、`trace_id`、`status: in_progress`，并带 `Retry-After` 头 |
| 同一个键配了不同内容 | 409 | `idempotency_conflict` |
| 上一次尝试的下落不明 | 409 | `turn_outcome_unknown` |

不带 `Idempotency-Key` 的回合不去重，每次提交都是一次新的回合。

## 回合预算

单个回合的模型预算由环境变量决定。缺省值与运行时一直使用的相同，因此不配置时行为不变。

| 变量 | 缺省 | 取值范围 | 含义 |
| --- | --- | --- | --- |
| `AGENT_MAX_STEPS` | `4` | 1–32 的整数 | 一个回合最多调用模型几次 |
| `AGENT_TOTAL_TIMEOUT_SECONDS` | `180` | 大于 0 且不超过 600 | 一个回合的模型与工具总预算（秒） |
| `TURN_RESERVATION_LEASE_SECONDS` | `240` | 大于 0 的数 | 幂等占位的租期（秒） |
| `AGENT_MAX_READ_TOOL_CALLS` | 与 `AGENT_MAX_STEPS` 相同 | 0–64 的整数 | 一个回合最多调几次只读工具 |
| `AGENT_MAX_WRITE_PROPOSALS` | `1` | 0–64 的整数 | 一个回合最多产生几个写入提议；`0` 表示只读 Agent |
| `AGENT_RUNTIME_PROMPT` | 关闭 | `on` / `true` / `1` / `yes` | 是否给模型运行时提示契约，见[提示契约 ADR](../design/agent-runtime-prompt-contract.md) |

- 非法值会让进程启动失败并说明是哪个变量，不静默退回缺省值。
- 缺省的时间预算是 180 秒而不是更短的数：实测一个带 reasoning 的真实模型跑完一轮要 97 秒
  （三次模型调用），更短的预算会让回合在模型答完之前以 `total_timeout` 结束。
- 步数预算是同一个预算的两面：工具调用次数默认跟随步数上限。
- **工具预算按风险级别分开**：读调用和写提议各有自己的额度，额度用完时回合以
  `tool_budget_exhausted` 结束，与"步数用完"是两回事。读额度默认跟随步数上限，
  写额度默认是 1，也就是一个回合最多产生一个写入提议。
  见[工具预算与风险级别 ADR](../design/tool-budget-by-risk-level.md)。
- **总预算必须短于占位租期**：装配时会校验 `预算 + 15 秒提交余量 < 租期`，不满足就拒绝启动。
  租期在运行途中过期会让同键重复请求被判定为"下落不明"或被新请求接管，从而破坏"只花一次模型调用"的保证。
- 预算耗尽时，错误会带上实际用掉的步数与上限（例如 `max_steps`，`steps=4`，`max_steps=4`）。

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

未预期的服务端错误同样使用这个信封，错误码为 `internal_error`，状态码 500。

## SSE 事件

事件类型固定为：`run_started`、`stage`、`tool_proposed`、`confirmation_required`、`tool_result`、`token`、`completed`、`failed`。当前非流式模型适配器会发出除 `token` 外的运行事件；每个已发出事件包含 `event_id`、`trace_id`、`run_id`、`created_at` 和事件专属 data。读取 SSE 不会重新提交回合；客户端应按 `run_id`/`event_id` 去重。

## Trace

Trace 可串起 API → Agent → RAG/Tool → Persistence；只记录阶段耗时、token、状态、错误分类和安全摘要，不记录完整 Prompt、全文文档、密钥或 Authorization。
