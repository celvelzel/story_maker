# 只读工具去重与本地一致性检查 ADR

状态：已实施
日期：2026-12-28
关联：[回合幂等与占位 ADR](turn-idempotency-contract.md)、[世界契约与工具依赖边界 ADR](world-contract-and-tool-boundaries.md)、[工具调用审计 ADR](tool-call-audit-confirmation.md)

## 决策摘要

1. **同一次运行里，参数相同的只读工具调用只执行一次。** 第二次命中缓存，直接复用第一次的
   结果，并把它重新绑定到第二次调用的 `tool_call_id` 上。
2. **写工具永远不走缓存，并且执行后清空缓存。** 写会改变世界；改变之后，缓存里的读
   已经不是同一个问题的答案了。
3. **Agent 的一致性检查只跑确定性的规则层和时间层。** 故事主流程的模型辅助仲裁保持不变，
   但 Agent 工具里的检查不再发任何网络请求。

## 为什么做这件事

### 一、重复的只读查询是真实的浪费

模型经常把同一个问题问两遍，尤其是"这个世界里有什么"这类问题。第一遍的结果已经在手上了，
第二遍只是把同样的工作再做一次。在真实模型上，这既是延迟也是钱。

[运行时提示 ADR](agent-runtime-prompt-contract.md) 里已经试过用提示减少重复查询，结论是
效果不稳定：换模型后行为就变（`auto/minimax-m3.1-flash` 和 `auto/deepseek-v4.1-flash`
更容易反复查询）。提示是建议，运行时是事实——把去重做进运行时，就不依赖模型听不听话。

### 二、工具里的隐藏网络调用

`check_story_consistency` 原本调用 `ConflictDetector.check_all()`，而它会跑三层：规则层、
时间层、LLM 层。LLM 层用的是**故事主流程的**客户端——另一个配置、另一套地址、另一个超时。
这带来三个问题：

- 一次便宜的本地读，变成了工具里的一次网络调用，而工具本身有独立的超时和预算。
- 工具的调用方和被调用的模型不是同一个约定，工具回答的是另一个模型的问题。
- 实测单次约 8.2 秒。一个 Agent 回合的预算是 180 秒，同样的读在里面可能吃掉将近十分之一。

### 三、诚实性要求

这是一次**能力削减**，不是纯优化。Agent 的一致性检查现在看不到"图谱摘要层面的语义矛盾"，
只看到确定性的互斥关系和时序矛盾。凡是依赖这条能力的说法，都必须写清楚边界。

## 决策细节

### 去重的键

键是 `工具名 + 参数的规范化 JSON`（键排序、保留非 ASCII 字符）。
所以 `{"entity_name":"ada","entity_type":"person"}` 和 `{"entity_type":"person","entity_name":"ada"}`
是同一个问题，会被去重；而 `entity_name` 不同就是不同的问题，不会被去重。

缓存的生命周期是**一次运行**（`AgentRuntime.run()` 的一次调用）。跨运行不保留，
因为世界在两次运行之间可能已经被改过。

### 写工具的例外

写工具（`risk_level == "write"`）不读缓存，也不写缓存，并且在成功执行后**清空整个缓存**。
理由是：写改变了世界，缓存里的读结果不再描述当前的世界，继续复用会给出过期的答案。

当前工具集里写工具会以"等待确认"结束回合，所以清空缓存目前是防御性代码；工具集变一变，
它就会真正起作用。

### 一致性检查的分层

`ConflictDetector.check_all()` 新增关键字参数 `include_llm`，默认 `True`，
**故事主流程的行为完全不变**。Agent 的工具走 `include_llm=False`，只跑规则层和时间层。

返回值新增 `checked_layers`，让调用方知道自己拿到的是哪几层的结果：

```json
{
  "world_version": 0,
  "conflicts": [...],
  "count": 0,
  "checked_layers": ["rule", "temporal"]
}
```

工具描述也同步改写为
"Check candidate story text for rule and timeline contradictions without changing world state."，
让模型从工具清单里就知道这个工具不联网、只看确定性的两类矛盾。

## 代价与边界

| 项目 | 情况 |
| --- | --- |
| Agent 的一致性检查 | **不再**发现 LLM 层的语义矛盾（例如"图谱里没有但故事里说有的"） |
| 故事主流程 | **不受影响**，仍走完整三层，冲突仲裁行为不变 |
| 一致性检查耗时 | 从约 8.2 秒降到毫秒级 |
| 去重的边界 | 只在一次运行内生效；只对只读工具生效 |
| 去重可能出错吗 | 参数相同且工具是只读的，两次调用之间世界没变（否则写会清空缓存），所以答案是同一个 |

## 实现

| 位置 | 职责 |
| --- | --- |
| `src/agent/runtime.py` | 运行内缓存、命中时的结果复用与 `tool_call_id` 重绑、事件与审计里的 `cached` 标记 |
| `src/agent/tools/world_tools.py` | 一致性检查工具的描述改写 |
| `src/engine/world_state_service.py` | `check_consistency` 走确定性层，返回 `checked_layers` |
| `src/knowledge_graph/conflict_detector.py` | `check_all(include_llm=...)` 开关，默认保持原行为 |

## 验证

```bash
python -m pytest tests/agent/test_read_deduplication.py tests/engine/test_consistency_layers.py -q
python -m pytest -m "not model and not network" -q
python -m tests.evaluation.agent_behaviour_runner
```

- `tests/agent/test_read_deduplication.py`：同一次读只执行一次、两次调用各自拿到答案、
  参数按值比较而不是按顺序、写工具不走缓存、写之后缓存被清空、审计记录这次命中。
- `tests/engine/test_consistency_layers.py`：Agent 的检查不发任何网络请求、
  仍然找得到规则冲突、故事主流程仍然问模型、也可以被要求不问。
- 行为评测新增场景 `the_same_read_is_executed_once`，并把步数预算场景改成四个不同的查询，
  使它仍然测的是失控的 Agent 而不是缓存。

全量离线回归 **529 passed / 13 skipped**，架构门禁 **10 passed**。
