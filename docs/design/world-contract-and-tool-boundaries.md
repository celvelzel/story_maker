# StoryWeaver 世界契约与工具依赖边界 ADR

状态：已实施（B6 · 2026-12-01）  
关联：[平台架构决策](agent-platform-architecture.md)、[应用用例层 ADR](application-use-cases.md)、[架构治理实施计划](architecture-governance-plan.zh.md)

## 决策摘要

三件事各自只有一个权威来源：

1. **世界的词汇**由 `settings.KG_ENTITY_TYPES` / `settings.KG_RELATION_TYPES` 定义，知识图谱自己回答「能不能存下这个类型」。
2. **Agent 的写权限**是工具的策略，独立于世界的词汇：新增一种可识别实体不会让 Agent 获得写它的权限。
3. **世界的快照**由 `WorldStateGateway` 拥有，调用方不再直接接触 NetworkX 图。

工具上下文不再用 `metadata` 字典传递能力，改为两个有名字、有类型的字段。

## 三套词汇的关系

原来的代码里存在三处类型清单，它们今天内容相同，但表达的是三件不同的事：

| 清单 | 位置 | 含义 |
| --- | --- | --- |
| 世界的词汇 | `config.py` 的 `Settings.KG_ENTITY_TYPES` / `KG_RELATION_TYPES` | 这个世界可能包含哪些类型；可配置 |
| 抽取器的别名 | `src/knowledge_graph/relation_extractor.py` 的 `_TYPE_SYNONYMS` | 把模型返回的 `npc`、`weapon` 之类的词归一到世界的词汇 |
| Agent 的写权限 | `src/agent/tools/world_tools.py` 的 `WRITABLE_ENTITY_TYPES` / `WRITABLE_RELATION_TYPES` | Agent 被允许写入世界的类型；固定的字面量 |

把三者混为一谈会出两个方向的问题：

- 如果写权限直接读 `settings.KG_ENTITY_TYPES`，运维给世界加一个 `artifact` 类型，Agent 就自动获得了写 `artifact` 的权限——权限在没有任何评审的情况下变宽了。
- 如果两者完全独立而不检查兼容性，Agent 可能被允许写一种图存不下的类型。`KnowledgeGraph.add_entity` 对不认识的类型不报错，而是静默降级成 `unknown`（`src/knowledge_graph/graph.py`）：Agent 以为自己写了 `creature`，图里存的是 `unknown`。

## 现在的规则

```text
世界的词汇（可配置）
    ├── 抽取器把别名归一到这里
    └── 图按这里校验；存不下就说存不下

Agent 的写权限（固定字面量）
    └── 必须是世界词汇的子集；写一个图存不下的类型会被拒绝
```

落地方式：

- `KnowledgeGraph.accepts_entity_type()` 与 `KnowledgeGraph.accepts_relation_type()` 由图自己回答，不向外泄露 `settings`。
- `WorldStateGateway._apply_operation` 在写入前调用这两个方法，不符合就抛 `ValueError`。因为写入是「先在副本上应用、全部成功才替换」，一次被拒绝的写入不会留下半个世界。
- 写权限集合改名并冻结为 `frozenset`，注释写明它与 `settings` 的关系。

这三件事由 `tests/agent/test_world_write_policy.py` 固定：可写类型是世界词汇的子集；给世界加一种类型不会扩大写权限；被拒绝的写入不改变世界；抽取器仍然归一到世界词汇。

## 快照归网关所有

`src/application/world.py` 之前直接调用 `world.kg.to_dict()` 并自己 `KnowledgeGraph.from_dict(...)` 还原。这让 API 适配层知道了图的序列化细节。

现在网关提供两个方法：

```python
WorldStateGateway.from_snapshot(snapshot, version=...)   # 还原
gateway.snapshot()                                       # 导出
gateway.entity_count / gateway.relation_count             # 只读统计
```

公开的 `kg` 属性已删除。调用方只有三个，都已迁移：应用层的两个转换函数，和 `tests/agent/test_registry_and_world.py`。

## 工具上下文

`ToolContext` 原本带一个 `metadata: Dict[str, Any] | None` 字典，检索器和 `world_id` 塞在里面，取用靠字符串键。仓库里检索过全部构造点：只有 `world_id` 和 `retriever` 两项，没有第三方注入点。

现在改为具名字段：

```python
ToolContext(session_id, run_id, world, trace_id, world_id=..., retriever=...)
```

检索能力用 `LoreSearch` 协议声明。协议定义在 `src/agent/tools/base.py`——**由消费方声明接口**，而不是让 `src.agent` 去 import `src.retrieval`。`src.retrieval` 依赖 `src.persistence` 与 `src.agent`，反向依赖会形成环，所以接口必须留在 agent 一侧；`src/retrieval/publication.py` 的 `LoreSearchService` 结构上满足该协议。

`world_id` 与 `session_id` 是两个概念：`world_id` 是检索的世界范围，`session_id` 是会话标识。今天应用层把两者填成同一个值，所以 `ToolContext.scope` 在 `world_id` 为空时回退到 `session_id`，行为与原来完全一致。两者何时应当不同，属于 D08。

## 删除测试

| 被删的东西 | 删除后复杂性去了哪里 |
| --- | --- |
| `ToolContext.metadata` 字典 | 去了两个具名字段，取用不再靠字符串键 |
| `WorldStateGateway.kg` 公开属性 | 去了 `snapshot()` / `from_snapshot()` / `entity_count` |
| `SessionService._tool_metadata` | 去了 `ToolContext` 的构造参数 |

## 待确认

- **D04** 工具权限目前只有风险级别（读/写），没有身份维度。「哪些世界可以写」还没有答案。
- **D08** Agent 的检索范围与文档发布范围的关系仍待产品确认。

