# 回合幂等与占位 ADR（D05 结清）

状态：已实施。取代 D05 在[下一步计划](architecture-governance-plan.zh.md#下一步计划)中的待办条目。

## 要解决的问题

同一个 `Idempotency-Key` 的重复提交过去会各自跑一次 Agent：两次模型调用、两次计费，最后一次写库撞上唯一约束，被翻译成 `409 idempotency_conflict`。客户端无法区分"我的请求已经在跑"和"这个键被别的内容用过了"，只能盲目重试。

契约要回答四个问题：

1. 同一个请求还在处理时，重复提交发生什么？
2. 同一个键配不同的内容时发生什么？
3. 已完成的请求重复提交时发生什么？
4. 上一次尝试失败时，客户端能不能重试？

## 占位：先占键，再跑模型

回合开始前，应用层先写一行 run，占住 `(session_id, idempotency_key)`。这行 run 只有身份和状态，没有结果：

| 字段 | 含义 |
| --- | --- |
| `idempotency_key` | 会话内唯一的请求键，沿用既有的唯一约束 |
| `request_fingerprint` | 请求内容的摘要（消息的 SHA-256）。同一键配不同内容时据此拒绝 |
| `attempt_id` | 本次尝试的身份。重试保留 run、换一个新 attempt |
| `state` | 占位期间是 `running`，结束后是 `completed`、`awaiting_confirmation` 或 `failed` |
| `response_payload` | 结果快照。占位期间为空 |

占位行和结果是同一个 run 的两个阶段，因此不需要新表，也不需要迁移：新增的两个字段存在 run 的 `payload` JSON 里，旧行读出来是没有这两个字段的，按旧契约处理。

模型调用仍然在事务之外进行，占位和结果各自单独提交：

```
读取会话与已有 run ──► 占位提交 ──► 模型调用 ──► 结果与消息提交
   （一个事务）        （一个事务）   （无事务）    （一个事务）
```

## 状态机

| 已有 run 的状态 | 判定 | 客户端看到 |
| --- | --- | --- |
| `running`，租约内 | 请求正在处理 | `202 Accepted`，响应带持有该请求的 `run_id` 和 `Retry-After` |
| `running`，租约已过 | 上一次尝试的下落不明 | `409 turn_outcome_unknown`，不自动重跑，客户端换新键重开 |
| `completed` / `awaiting_confirmation` | 已经回答过 | 重放已存快照，不再调用模型 |
| `failed` / `cancelled` | 结果已知，是失败 | 允许客户端用同一个键重跑 |
| 指纹不一致 | 同一个键配了不同内容 | `409 idempotency_conflict` |

`202` 不是错误：请求没有被拒绝，它已经在跑。客户端应按 `run_id` 轮询 `GET /api/v1/runs/{run_id}/trace`，或等 SSE 事件流。

## 失败与重试

- **明确的失败**（模型报错、工具失败、写入失败）会把 run 标成 `failed`，结果已知，客户端可以用同一个键重跑，重跑保留 run、换新 attempt。
- **不明的下落**（进程被杀掉、机器断电）只会留下 `running` 的占位。租约（默认 240 秒，可用 `TURN_RESERVATION_LEASE_SECONDS` 调整）过后，系统不猜上一次有没有成功，也不自动重跑模型，而是回 `409 turn_outcome_unknown`。客户端要用新的键重开这个回合。
- 写入结果失败时，占位行会在单独的事务里被标成 `failed`；这一步本身失败时，行会停在 `running`，按租约规则处理。
- 尝试结果写回前会核对 `attempt_id`。如果期间被另一次尝试接管，本次结果不会被覆盖。
- **租期必须长于单个回合的总预算。** 装配时会校验 `回合预算 + 15 秒提交余量 < 租期`，不满足就拒绝启动。
  否则租约会在运行途中过期，同键重复请求就会被判成"下落不明"或被新请求接管——两种情况都会让
  "同一个键只花一次模型调用"的保证失效。回合预算本身由 `AGENT_MAX_STEPS` 和
  `AGENT_TOTAL_TIMEOUT_SECONDS` 决定，见[平台契约](../api/platform-contract.md#回合预算)。

## 传输层

| 情况 | 状态码 | 错误码 |
| --- | --- | --- |
| 请求正在处理 | 202 | 无（响应体是 `run_id`、`trace_id`、`status: in_progress`） |
| 同一个键配了不同内容 | 409 | `idempotency_conflict` |
| 上一次尝试下落不明 | 409 | `turn_outcome_unknown` |
| 未预期的服务端错误 | 500 | `internal_error` |

500 也用统一错误信封：内部原因只进日志，不回显提示词、上游正文或异常文本。

## 部署和回退

没有新的 Alembic 修订：新增字段存在既有 `payload` JSON 列里，旧行不受影响，旧的数据库直接可用。回退应用代码即可，旧代码会忽略这两个字段。

本机单进程是当前范围（D04）。多进程部署时，唯一约束仍然保证同一时刻只有一行占位，但租约与"下落不明"的判断会变得依赖进程存活，跨进程接管需要额外的存活探测，本轮不做。

## 验证

- `tests/application/test_turn_reservation.py`：重复请求只跑一次模型、同键不同内容被拒、失败可重试、租约过期不自动重跑、无键请求不受阻。
- `tests/application/test_backend_contract.py`：内存、SQLite、PostgreSQL 上同一份契约，包括两个并发请求只触发一次模型调用。
- `tests/api/test_turn_idempotency.py`：202 响应体与 `Retry-After`、409 两种错误码、500 统一信封。

