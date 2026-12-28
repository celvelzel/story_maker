# 运行时提示的对照实验

生成日期：2026-12-28

模型：`auto/glm-5.3-flash`　每个场景每个变体跑 1 次

复现命令：

```bash
python -m tests.evaluation.agent_prompt_experiment --repeats 3
```

## 这份实验问什么

运行时一直把工具清单（`tools` 参数）传给模型，所以模型**知道有哪些工具**。
它不知道的是**什么时候该停**——于是在空世界上反复查询，直到预算耗尽。

这份实验比较两种运行：

- **without_prompt**：只有工具清单，没有 system 消息（改动前的行为）；
- **with_prompt**：多一段 system 消息，说明「先查后答」「写操作要等人确认」
  「资料不足就明说」和「最多 N 步内给出终答」。

**提示词本身不改变权限**：写权限仍在工具白名单和策略层，写入仍然要等人确认。

## 结果

| 变体 | 给出终答 | 到达确认 | 平均步数 | 平均工具调用 | 平均耗时 |
| --- | --- | --- | --- | --- | --- |
| `with_prompt` | 67% | 33% | 2.0 | 1.67 | 27.97s |
| `without_prompt` | 67% | 0% | 2.33 | 1.67 | 22.7s |

### 逐次记录

| 场景 | 变体 | 终止原因 | 步数 | 工具调用 | 耗时 |
| --- | --- | --- | --- | --- | --- |
| `answer_a_question` | `with_prompt` | `final_answer` | 2 | 1 | 9.27s |
| `read_the_world` | `with_prompt` | `final_answer` | 2 | 1 | 14.49s |
| `propose_a_write` | `with_prompt` | `None` | 2 | 3 | 60.15s |
| `answer_a_question` | `without_prompt` | `final_answer` | 1 | 0 | 16.46s |
| `read_the_world` | `without_prompt` | `final_answer` | 2 | 1 | 11.73s |
| `propose_a_write` | `without_prompt` | `max_steps` | 4 | 4 | 39.92s |

## 这个实验不测什么

- 不测语言质量。两种变体都只记录回答的**长度**，不评价文笔。
- 不测统计显著性。样本是几次运行，不是几千次；能看出方向，不能当结论。
- 不测别的模型。换一个模型要重跑，因为模型自己的倾向差别很大。
