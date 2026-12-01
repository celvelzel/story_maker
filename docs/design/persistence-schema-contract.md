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
- `0004_agent_run_idempotency_scope` 在 PostgreSQL 删除遗留的全局唯一约束。`0006_sqlite_session_keys` 为 SQLite 补齐同一行为，只有检测到旧约束时才复制重建 `agent_runs`，保留记录与会话级索引。回退到 0005 时不重新施加全局约束，因为它会拒绝升级后合法的跨会话同键记录。
- 历史修订保持可重放，`alembic upgrade head` 仍可从 `0001` 一路升级。

## 现有数据库的数据影响

- 受影响的库：由旧 ORM 的 `create_all` 创建、且 `agent_runs` 上存在单列唯一约束的库。
- 数据层面没有风险：该约束比复合唯一约束更严格，不会产生重复数据，删除它只会放宽限制。已有的行在复合唯一约束下依然合法，不需要清理或重写。
- 由 `alembic` 正常升级的库没有这个约束，迁移是空操作。
- 由 `create_all` 创建的库没有 `alembic_version` 记录。先备份并在副本核对结构指纹，再按确切的基线修订执行 `alembic stamp` 与 `alembic upgrade head`。例如，确认包含 0003 已有的文档类型列、且仍是 0003 的工具表结构后，才标记 0003。已有 Alembic 记录的库从当前修订升级。

## 防回归门禁

- `tests/persistence/test_schema_contract.py`：分别用两条路径建库，比较结构指纹（列、索引、唯一约束），并断言幂等键的唯一范围是 `(session_id, idempotency_key)`。把旧的 `unique=True` 写回去，这道门禁会失败。
- `tests/persistence/test_migration_convergence.py`：在 SQLite 验证有名与无名的旧全局约束，在真实 PostgreSQL 验证旧结构与规范结构（需要 `TEST_DATABASE_URL`）。回归确认旧行保留，跨会话可复用同一个键，同一会话内仍拒绝重复。
- `src/persistence/schema.py::schema_fingerprint` 是运维比对实库结构时使用的同一套指纹定义。

## 行为契约：三个后端

同一套用例在内存、SQLite 文件和 PostgreSQL 上必须给出同样的可观察结果。`tests/application/test_backend_contract.py` 用 9 个场景 × 3 个后端固定这条契约：回合提交、幂等重放、跨会话同键、批准写入、拒绝不改世界、确认只处理一次、过期版本被拒、中途失败不留半个世界、批准与拒绝并发。

修复前实测到三处后端分歧：

| 分歧 | 内存后端 | SQLite | PostgreSQL |
| --- | --- | --- | --- |
| 中途失败留下半个世界 | 会（`commit`/`rollback` 是空操作） | 不会 | 不会 |
| 同一会话同键写入两个 run | 会（不校验唯一范围） | 不会（数据库约束） | 不会 |
| 批准与拒绝并发时双双成功 | 不会 | **会** | 不会 |

修复方式：

1. **内存后端有了事务。** 每个工作单元带一份撤销日志，写操作登记自己的撤销动作；失败退出或显式回滚时按相反顺序撤销，并且只撤销自己写过的键，不影响别的会话。`__exit__` 遇异常自动回滚，与 SQL 一致。
2. **两个后端都按 `(session_id, idempotency_key)` 拒绝重复的 run。** 内存后端在锁内检查，SQL 后端先查后写，并把唯一约束冲突转成同一个领域错误 `DuplicateIdempotencyKey`。
3. **SQLite 的事务改为 `BEGIN IMMEDIATE`。** SQLite 没有行锁，事务默认以读快照开始，第二个写者会用旧快照覆盖第一个写者。改为一开始就取写锁后，第二个写者等待锁，再读到的是已提交的状态，于是只有一个决定生效。
4. **竞争失败者拿到的是 409，不是 500。** 仓库在确认已被处理时抛 `ConfirmationAlreadyActed`，用例层把它转成 `confirmation_already_acted`（409）。

并发用例连续 8 轮结果稳定，不是偶然通过。

## 工具调用审计

- `0005_tool_call_identity` 为 `tool_calls` 添加风险级别，并删除错误限制回合只能记录一次调用的唯一约束。主键和按 run 查询的索引保留。旧行的 JSON 和幂等键原样保留，历史风险级别标成未知。
- 新行以 `tool_proposed` 事件 UUID 为主键。每次模型调用尝试各有一个 UUID，即使模型复用了调用 ID。新行的旧幂等键列留空，回合重复提交由 `agent_runs` 的会话级键处理。
- SQLite 和 PostgreSQL 都测试了原始迁移链、带历史行的升级、回退和再次升级。同一组应用契约覆盖内存、SQLite 和 PostgreSQL。端到端测试经由提交回合入口读取已提交的审计记录，因此断开生产接线时 CI 会失败。
- 升级应用前先在目标库的副本验证 `alembic upgrade head`。旧应用可以保留新版结构运行。结构回退会丢弃风险级别列，需先备份。若外部写入造成旧键重复，回退在修改表前会拒绝执行。

## 仍然待确认

- D06：活跃数据库由 Alembic 还是 `create_all` 创建。若现场存在 `create_all` 建出的库，需要运维确认执行 `stamp` + `upgrade` 的窗口。
- 同一会话、同一幂等键并发提交：两个请求可能都调用模型（重复费用），后提交的一个以 `idempotency_conflict`（409）结束。是否改为预留 run、返回进行中的结果或可重试，属于 D05 的产品决定，本次不自行决定。
- 409 这个状态码是为跨后端一致而选定的一致映射。D05 若给出别的语义（例如返回进行中的副本），需要同步修改 `ERROR_STATUS` 与用例层。
