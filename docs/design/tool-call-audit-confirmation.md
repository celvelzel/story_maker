# 工具调用审计落库确认单（D05）

状态：**待产品确认**。本文件是架构治理计划的待确认事项 D05 的可勾选版本。
开发侧已经完成的准备见第 1 节；需要产品/运维决定的问题列在第 2 节；
确认到达后的实施批次见第 3 节。

关联：任务池 T15、[架构治理计划](architecture-governance-plan.zh.md) 第 8 节 D05、
[用例层 ADR](application-use-cases.md)、[平台架构说明](agent-platform-architecture.md)。

---

## 1. 已核实的事实（不需要你确认）

以下是实测结果，直接决定了下面每个问题的选项范围。

| 事实 | 位置 | 含义 |
|---|---|---|
| 运行事件只记工具名、调用 id、成功与否、耗时 | `src/agent/runtime.py:82`、`src/agent/runtime.py:94` | 事件流里**没有**参数、**没有**结果正文、**没有**错误详情 |
| `tool_calls` 表已存在 | `src/persistence/models.py:52` | 字段：`call_id`(PK)、`run_id`、`name`、`arguments`(JSON)、`result`(JSON 可空)、`idempotency_key`(可空)、`created_at`；唯一约束是 `(run_id, idempotency_key)` |
| `ToolCallRecord` 传输对象已存在 | `src/persistence/ports.py:50` | 含 `tool_call`（带 `arguments`、`risk_level`、`retryable`、`timeout_seconds`）与 `result`（带 `data`、`error`、`elapsed_ms`） |
| 端口 `UnitOfWork.record_tool_call` 已定义 | `src/persistence/ports.py:108` | 契约已就位 |
| 两个后端都实现了该端口 | `src/persistence/repositories.py:183`（内存，含撤销日志）、`src/persistence/repositories.py:422`（SQLAlchemy） | 实现已在，**但生产路径没有任何调用方，两个后端也都没有测试** |
| 回合级幂等键按**会话**唯一 | `src/persistence/ports.py:107`、`src/persistence/repositories.py:190`、`src/persistence/repositories.py:427` | B4 的语义是 `(session_id, idempotency_key)`，与工具表上的 `(run_id, idempotency_key)` **粒度不一致** |
| 失败面不得回显提示、上游正文或凭据 | `src/utils/failures.py:19`（B8 已生效） | 落库内容必须服从同一条规则，不能因为进了数据库就把原文存下来 |

**一句话结论**：落库需要的表、对象、端口和两个后端全部在位，缺的是「存什么、存多久」这个产品决定，以及随之而来的接线与契约测试。

---

## 2. 需要决定的问题

每题给出可直接勾选的选项，并标注各选项的后果。
**不需要你在选项之间做技术权衡以外的解释**，只要圈选即可。

### Q1 工具参数（`arguments`）存什么？

参数里可能包含玩家输入、检索关键词、目标实体名。

- [ ] **A. 只存参数名，不存参数值**
      存 `{"target": "…"}` 的键名列表或参数指纹。检索不到具体内容，但足以复盘"调了哪个工具、带了几个参数"。
- [ ] **B. 全存**
      排查问题最直接，但数据库里会出现玩家原话。
- [ ] **C. 不存参数这一列**
      只留工具名与调用 id，参数完全不留。

> 说明：`arguments` 是 JSON 列，本身没有大小限制，B 选项需要配合 Q6 的上限策略。

### Q2 工具结果（`result.data`）存什么？

结果里可能包含世界状态、检索片段、生成正文。

- [ ] **A. 全存**
      可完整复盘一次回合，但行体积会随世界状态增长。
- [ ] **B. 截断存储**
      存前 N 字符/N 项，剩余部分只记长度与摘要哈希。
- [ ] **C. 不存结果正文**
      只保留 `ok`、`elapsed_ms` 与错误信息。

### Q3 失败信息（`result.error`）存什么？

现状：`AgentErrorObject` 有 `code`、`stage`、`message`（≤500 字）、`retryable`、`details`（自由字典）。
其中 `message` 与 `details` 可能包含上游正文、玩家输入或凭据。

- [ ] **A. 存 `code` + `stage` + `retryable`，不存 `message` 与 `details`**
      与 B8 的 `safe_reason` 完全一致，失败原因用类型与状态码表达。
- [ ] **B. 存 `message`，不存 `details`**
      可读性更好，但与 B8 现行规则冲突，需要同步放宽 `safe_reason` 的适用范围。
- [ ] **C. 全存**
      仅在确认审计数据不会外泄、且有脱敏管线时可选。

### Q4 保留多久？

- [ ] **A. 随会话保留**
      会话被删除时一并删除。实现最简单，不需要定时任务。
- [ ] **B. 固定天数**（请填写：____ 天）
      需要一个按 `created_at` 清理的后台作业或 CLI 命令。
- [ ] **C. 永久保留**
      需要考虑备份与清理策略，长期成本最高。

### Q5 幂等键的粒度怎么定？

现状不一致：回合级幂等键按 `(session_id, idempotency_key)` 唯一（B4），
而 `tool_calls` 表上的唯一约束是 `(run_id, idempotency_key)`。
同一个会话用同一把键重放时，会跨多个 run，工具表的约束拦不住重复。

- [ ] **A. 工具表改用 `(session_id, idempotency_key)`**
      与 B4 对齐，重放被可靠拦截。需要一个 Alembic 修订改约束并加 `session_id` 列。
- [ ] **B. 保持 `(run_id, idempotency_key)`**
      只保证单个回合内不重复，跨回合重放不受约束保护。
- [ ] **C. 工具调用不参与幂等**
      `idempotency_key` 一律留空，去掉唯一约束。幂等完全由回合层负责。

### Q6 JSON 列的大小上限怎么定？

`arguments` 与 `result` 都是无上限 JSON 列。

- [ ] **A. 定一个字节上限，超限则截断并标记**
      请填写：____ KB（建议 16 KB）。
- [ ] **B. 不设上限**
      需要接受单行可能很大的风险。

### Q7 记录哪些工具？

- [ ] **A. 全部工具都记**
      可审计性最好，但只读的检索类工具调用量最大。
- [ ] **B. 只记写入类与高风险工具**
      `risk_level` 已在 `ToolCall` 里，需要先确认哪些取值算"高风险"。
- [ ] **C. 全部记，但只读工具只记名字与结果状态**

### Q8 谁可以查看这些记录？

- [ ] **A. 只有开发者通过数据库查看**
      不新增任何对外接口。
- [ ] **B. API 增加只读查询接口**
      需要同时确定鉴权口径（与 D04 身份与多租户相关）。

---

## 3. 确认之后的实施批次

下面这些工作不需要再做任何决策，勾选完第 2 节即可直接开工。

1. **接线**：在 `src/application/` 的回合用例与确认用例里，于同一个事务内调用
   `UnitOfWork.record_tool_call`；运行事件保持只记摘要，与审计表职责分离。
2. **结构对齐**：按 Q5 的结论补 Alembic 修订（新增 `session_id` 列或去掉唯一约束），
   并同步 `src/persistence/models.py`、`src/persistence/ports.py` 与两个后端实现。
3. **契约测试**：为内存后端与 SQLAlchemy 后端补**同一组**契约用例
   （同一份测试对两个后端运行），覆盖：写入后可读回、幂等键重复时的行为、
   字段截断策略、空结果与失败结果的两种形态。
4. **门禁**：把"生产路径必须存在 `record_tool_call` 调用方"写进架构门禁，
   避免以后再次出现"表在、端口在、就是没人调用"的状态。
5. **文档**：更新 [平台架构说明](agent-platform-architecture.md) 与
   [持久化结构契约 ADR](persistence-schema-contract.md)，把待接线状态改为已接线。

## 4. 影响与回退

- 接线只新增写入，不改变既有读取路径；回退 = 撤掉调用方，审计表里残留的行不影响功能。
- 结构对齐（Q5）涉及数据库迁移，属于**不可原地回退**的操作：需要先在副本上验证，
  并预留回滚脚本（保留旧列 + 停写）。
- Q1 选 B、Q2 选 A、Q3 选 B 或 C 时，数据库里会出现玩家原话与上游正文，
  这会**突破 B8 已确立的失败面规则**，需要在同一批次里一并写明数据边界与保留期。

## 5. 如果来不及决策

默认按下面这一组执行，它**不采集任何玩家内容**，可随时升级为更完整的记录：

| 题 | 默认 |
|---|---|
| Q1 | A（只存参数名） |
| Q2 | C（不存结果正文） |
| Q3 | A（`code` + `stage` + `retryable`） |
| Q4 | A（随会话保留） |
| Q5 | A（改用会话级幂等键） |
| Q6 | A（16 KB 上限） |
| Q7 | A（全部工具都记） |
| Q8 | A（只经数据库查看，不新增接口） |

这组默认值满足"能复盘调用了哪个工具、成没成功、耗时多久、多久以后还在"，
但不采集内容，也无法支撑按参数检索历史。

