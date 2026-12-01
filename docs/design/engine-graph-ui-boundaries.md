# StoryWeaver 引擎、图谱与界面边界 ADR

状态：已实施（B7 · 2026-12-01）  
关联：[世界契约与工具依赖边界 ADR](world-contract-and-tool-boundaries.md)、[架构治理实施计划](architecture-governance-plan.zh.md)

## 决策摘要

1. **图的查询与渲染由图自己提供。** 引擎和界面都不再访问 `kg.graph`，这个属性是 NetworkX 的实现细节。
2. **界面只调用引擎的公开方法。** 侧栏不再伸手进 `engine.option_gen` 或 `engine.kg`。
3. **读档先恢复策略，再建冲突解决器。** 存档里写的策略必须真的生效。

## 原来泄漏了什么

`KnowledgeGraph.graph` 是一个公开的 `nx.MultiDiGraph` 属性。它被引擎读了四次，被界面读了两次：

| 位置 | 用途 |
| --- | --- |
| `game_engine.py` 共指消解 | 取每个实体的名字和类型 |
| `game_engine.py` 实体抽取 | 取所有实体的键 |
| `game_engine.py` `kg_entity_names` | 取展示用名字 |
| `game_engine.py` 双重提取 | 取已有实体名传给模型 |
| `sidebar.py` 读档后重建选项 | 取摘要并生成选项 |
| `sidebar.py` 渲染图谱 | 把 NetworkX 图交给渲染器 |

后果有两个：换掉图实现要改六处；界面能绕过引擎的规则直接改图的状态。

## 现在的读法

图自己提供四个只读方法和一个渲染方法：

```python
kg.entity_keys()      # 所有实体的键
kg.entity_names()     # 所有实体的展示名
kg.entity_records()   # [{"text": 名字, "type": 类型}]，NLU 需要的形式
kg.render_html()      # 自包含的 HTML 页面
```

`render_kg_html` 现在只有 `KnowledgeGraph.render_html` 一个调用方。

引擎把这三个能力转成界面能问的问题：

```python
engine.kg_summary()          # 当前世界的摘要
engine.render_graph_html()   # 当前世界的图
engine.regenerate_options(story)   # 用当前世界为一段故事生成选项
```

侧栏读档后重建选项的代码从

```python
options = engine.option_gen.generate(last_story, engine.kg.to_summary()) if last_story else []
kg_html = render_kg_html(engine.kg.graph)
```

变成

```python
options = engine.regenerate_options(last_story)
kg_html = engine.render_graph_html()
```

`TurnResult` 仍然带 `kg_html`，对外契约没有变化。

## 读档的顺序缺陷

原来的 `load_game` 是这样写的：

```python
self.kg = KnowledgeGraph.from_dict(kg_data)
self.conflict_det = ConflictDetector(self.kg)
self.conflict_resolver = get_resolver(self.conflict_resolution)   # 用的是旧策略

self.conflict_resolution = game_data.get("conflict_resolution", self.conflict_resolution)  # 才恢复
```

冲突解决器在恢复策略之前就建好了，所以**存档里保存的冲突解决策略从来没有生效过**：`conflict_resolution` 属性被改成了存档里的值，但真正执行解析的对象还是载入前那一个。

同时，存档写入了 `importance_mode` 和 `summary_mode`，读档时却丢掉了。

现在先恢复四个策略，再重建图和冲突解决器。旧存档没有这些字段时保持当前值，行为不变。

`tests/engine/test_engine_save_load.py` 固定了这些行为：策略被恢复、解决器与存档一致、缺失字段时保持当前值、世界内容往返不变。

## 待确认

- **D08** 界面读档后重建选项，用的是载入后的世界摘要。如果产品希望读档完全还原当时的选项而不重新生成，需要把选项一并存入存档。

