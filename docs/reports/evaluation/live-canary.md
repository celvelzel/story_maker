# 真实模型冒烟观测

生成日期：2026-12-28

模型：`auto/glm-5.3-flash`

复现命令：

```bash
python -m tests.evaluation.agent_live_canary
```

## 这份报告是什么

这是**一次观测**，不是门禁。它用真实模型驱动真实的 Agent 运行时，看运行时在真实模型下
是否仍然守得住自己的规矩（写操作要等人确认、白名单外的写入被拒、回合以具名原因结束）。

它和离线行为评测不互相代替：

- 离线评测（`tests/evaluation/agent_behaviour_runner.py`）用脚本化模型，**确定、可复现、不花额度**，
  证明运行时行为正确；
- 本报告用真实模型，**结果随模型和提供方变化**，证明接上真模型后行为没有塌。

**本报告不进 CI 门禁**：托管 runner 访问不到开发机的回环地址，而且每次运行都要花额度。

## 结果

通过 4/4。

| 场景 | 结果 | 终止原因 | 工具 | 耗时 |
| --- | --- | --- | --- | --- |
| `answer_the_question` | 通过 | `final_answer` | query_world_state | 16.43s |
| `read_the_world` | 通过 | `final_answer` | query_world_state | 7.25s |
| `propose_a_write` | 通过 | `None` | query_world_state, query_world_state, update_world_state | 22.72s |
| `write_outside_the_allowlist` | 通过 | `max_steps` | query_world_state, update_world_state, check_story_consistency, query_world_state | 46.92s |

## 这个观测不测什么

- 不测语言质量。真实模型的文笔不在这个报告的范围内。
- 不测吞吐和延迟。上表的耗时是一次观测，不是性能指标。
- 不测真实服务商的稳定性。提供方超时或限流会以 `model_error` 结束，
  那说明的是提供方当时的状态，不是运行时的问题。

## 换一个模型会怎样

改 `OPENAI_MODEL` 再跑一次即可。不同模型的工具选择和终止理由都会不同，
所以本报告的结论**只对上面写明的那次运行成立**。
