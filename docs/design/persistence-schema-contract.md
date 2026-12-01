# StoryWeaver 持久化结构契约 ADR

状态：已实施（B4 · 2026-12-01）  
关联：[平台架构决策](agent-platform-architecture.md)、[架构治理实施计划](architecture-governance-plan.zh.md)、[应用用例层 ADR](application-use-cases.md)

## 决策摘要

回合的幂等键在**一个会话内**唯一。ORM 声明与 Alembic 修订必须描述同一个数据库；两条建库路径（`create_all` 与 `alembic upgrade head`）的结构指纹必须一致。

## 为什么按会话唯一

三处独立证据一致指向同一契约：

1. 仓库方法 `RunRepository.find_by_idempotency(session_id, idempotency_key)` 按会话查找。若键全局唯一，这个参数没有意义。
2. 修订 `0002_agent_run_idempotency` 只建立了复合唯一索引 `(session_id, idempotency_key)`。
3. HTTP 契约把 `Idempotency-Key` 定义在 `POST /api/v1/sessions/{session_id}/turns` 上，键的作用域是这次会话。

## 发现的漂移

ORM 曾在 `AgentRunModel.idempotency_key` 上声明 `unique=True`，即全局唯一。于是：

| 建库路径 | `agent_runs.idempotency_key` 约束 |
| --- | --- |
| `Base.metadata.create_all` | 单列唯一（全局）+ 复合唯一索引 |
| `alembic upgrade head` | 仅复合唯一索引 `(session_id, idempotency_key)` |

实测（SQLite，`create_all` 建库）：第一个会话用键 `shared-key` 提交回合成功，第二个会话用同一个键提交直接失败：

```
IntegrityError: (sqlite3.IntegrityError) UNIQUE constraint failed: agent_runs.idempotency_key
```

同一段代码在 `alembic upgrade head` 建出的库上两个会话都能成功。也就是说同一份部署在不同建库方式下行为不同，且与仓库契约相反。

## 修复

- 移除 ORM 的单列唯一声明，复合唯一索引成为唯一的权威约束。
- 新增修订 `0004_agent_run_idempotency_scope`：如果库里存在那个多余的单列唯一约束就删掉它。PostgreSQL 直接 `DROP CONSTRAINT`；SQLite 无法在不重建表的情况下删除约束，迁移给出警告并保持现状——该约束更严格，只会让第二个会话无法复用同一个键，不影响可用性。SQLite 属于一次性开发库，重建即可。
- 历史修订保持可重放，`alembic upgrade head` 仍可从 `0001` 一路升级。

## 现有数据库的数据影响

- 受影响的库：由旧 ORM 的 `create_all` 创建、且 `agent_runs` 上存在单列唯一约束的库。
- 数据层面没有风险：该约束比复合唯一约束更严格，不会产生重复数据，删除它只会放宽限制。已有的行在复合唯一约束下依然合法，不需要清理或重写。
- 由 `alembic` 正常升级的库没有这个约束，迁移是空操作。
- 由 `create_all` 创建的库没有 `alembic_version` 记录，执行升级前先 `alembic stamp 0003_document_media_type`，再 `alembic upgrade head`。

## 防回归门禁

- `tests/persistence/test_schema_contract.py`：分别用两条路径建库，比较结构指纹（列、索引、唯一约束），并断言幂等键的唯一范围是 `(session_id, idempotency_key)`。把旧的 `unique=True` 写回去，这道门禁会失败。
- `tests/persistence/test_migration_convergence.py`（需要 `TEST_DATABASE_URL`）：在真实 PostgreSQL 上复现旧结构，验证收敛迁移删掉多余约束、保留已有行，并允许另一个会话复用同一个键。
- `src/persistence/schema.py::schema_fingerprint` 是运维比对实库结构时使用的同一套指纹定义。

## 待确认

- D06：活跃数据库由 Alembic 还是 `create_all` 创建。若现场存在 `create_all` 建出的库，需要运维确认执行 `stamp` + `upgrade` 的窗口。
- D05：同一会话、同一个幂等键并发提交时的语义。并发下第二个请求可能重复调用模型，失败的请求当前以唯一约束冲突结束。进行中副本、进程中断恢复和重试语义仍待确认，本次不自行决定。
