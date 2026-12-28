# StoryWeaver 模型、配置与失败面契约 ADR

状态：已实施（B8 · 2026-12-01）  
关联：[平台架构决策](agent-platform-architecture.md)、[世界契约与工具依赖边界 ADR](world-contract-and-tool-boundaries.md)、[架构治理实施计划](architecture-governance-plan.zh.md)

## 决策摘要

1. **每个入口只有一个装配点。** 传统入口装配在 `config.py` 的 `Settings`，API 入口装配在 `apps/api/main.py` 的 `_build_default_model` / `_build_default_retriever`。两个进程可以有不同的契约，但同一个入口内不能有两处装配。
2. **失败按种类和大小报告，不按内容报告。** 日志、HTTP 响应和数据库记录都不回显提示、上游正文或凭据。
3. **空字符串等于没有配置。** 空的模型名退回默认值，而不是向提供方请求一个空名字。

## 两个入口的配置

| 键 | 所有者 | 默认 | 空字符串 | 外部费用 |
| --- | --- | --- | --- | --- |
| `OPENAI_API_KEY` | `Settings` / API 工厂 | 空 | 传统入口用空值建客户端；API 工厂退回离线演示模型 | 是 |
| `OPENAI_BASE_URL` | `Settings` / API 工厂 | 空 | 不传该参数，用提供方默认地址 | 取决于地址 |
| `OPENAI_MODEL` | `Settings` | `mimo-v2-flash` | 退回 `mimo-v2-flash` | 是 |
| `OPENAI_MODEL` | API 工厂 | `gpt-4o-mini` | 退回 `gpt-4o-mini` | 是 |
| `MIMO_MODEL` | `Settings` | `mimo-v2-flash` | 退回 `mimo-v2-flash` | 是 |
| `MIMO_API_KEY` / `MIMO_BASE_URL` | `Settings` | 空 | 退回 `OPENAI_*` | 是 |
| `EVAL_LLM_*` | `Settings` | `glm-5` / `https://open.bigmodel.cn/api/paas/v4` | 评测脚本自行处理 | 是 |
| `NLG_MODE` | `Settings` | `hybrid` | — | 取决于接法 |
| `KG_*` | `Settings` | 见 `config.py` | — | 否 |
| `DATABASE_URL` | API 工厂 | 空 | 用内存后端 | 否 |
| `QDRANT_URL` / `QDRANT_COLLECTION` | API 工厂 | 空 / `storyweaver_lore` | 空则没有检索器，端点返回 `retrieval_unavailable` | 否 |

同名变量在两个入口可以有不同契约：传统路径是单机叙事游戏，默认模型是本地部署的 `mimo-v2-flash`；API 路径要对接任意 OpenAI 兼容端点，默认是 `gpt-4o-mini`。这是两个进程的边界，不是两份配置。

## 模型设置按组解析

传统入口的云端客户端把设置**成组**解析，规则只有两条：

1. **哪一组在用，由这一组自己的配置决定。** `MIMO_API_KEY` 或 `MIMO_BASE_URL` 有值时用 Mimo 组，
   否则用 OpenAI 组。在用的一组里，地址、凭据和模型名一起取；不在用的一组的设置不借用。
   因此把 `OPENAI_BASE_URL` 指向本地网关时，问网关的就是 `OPENAI_MODEL`，不会被 `MIMO_MODEL` 覆盖。
2. **凭据不跨组。** 组在用但没有自己的凭据时，宁可没有凭据也不借用另一组的——凭据发到不匹配的地址就是泄漏。
   唯一允许跨组的是**地址**：Mimo 组没有自己的地址时可以用另一组的地址，因为地址不是秘密。

改动前的行为是三项分别回退（密钥回退 `OPENAI_API_KEY`、地址回退 `OPENAI_BASE_URL`、模型名优先 `MIMO_MODEL`），
于是"用 A 的地址问 B 的模型名"，目标服务没有该模型名时返回 404，而错误信息不指向是哪个变量错了。

`src/utils/api_client.py::resolve_api_target` 是这段规则的唯一实现；
`tests/utils/test_model_configuration.py` 覆盖了全部组合，并断言凭据不出现在分组描述里。
日志只写分组名和地址，不写凭据。

## 模型路由的真实情况

`src/utils/api_client.py` 里有一个路由器 `get_client_for_task(task_type)`，按 `NLG_MODE` 决定创意任务走本地、结构化任务走云端。

**运行时没有任何地方调用它。** 实际调用方全部直接使用模块级单例 `llm_client`（云端类型）：

| 任务 | 调用点 | 实际客户端 |
| --- | --- | --- |
| 开场与续写 | `src/nlg/story_generator.py` | `llm_client`（云端） |
| 选项生成 | `src/nlg/option_generator.py` | `llm_client`（云端） |
| 关系抽取 | `src/knowledge_graph/relation_extractor.py` | `llm_client`（云端） |
| 冲突检测与仲裁 | `src/knowledge_graph/conflict_detector.py` | `llm_client`（云端） |
| 存档命名 | `src/engine/naming.py` | `llm_client`（云端） |
| 评测脚本 | `scripts/eval/`、`scripts/data/` | `llm_client`（云端） |

因此 `NLG_MODE` 在当前代码路径上不产生任何效果。`config.py` 和路由器的注释现在直接写明这一点。

保留路由器供显式调用，公共文档按当前主流程说明。启用混合路由会让部分任务改用本地模型，这项行为变更归 **D07**。

## 修复的失败面

| 产生处 | 原来 | 现在 |
| --- | --- | --- |
| `LLMClient.chat` | `print` 出每条消息的前 100 个字符 | 记录条数和字符数，不记录内容 |
| `LLMClient.chat` 重试 | `print` 和日志都带完整异常文本 | 只记录异常类型和状态码 |
| `LLMClient.chat` 失败 | `RuntimeError` 里带完整异常文本 | `RuntimeError` 只带异常类型和状态码 |
| `LLMClient.chat_json` | JSON 解析失败时把两段上游原文写进日志 | 只记录两段原文的字符数和解析错误位置 |
| 上传文档失败 | 内部异常文本经 HTTP 返回给客户端 | 客户端收到固定文案和 `trace_id`；细节留在文档记录和日志里 |
| 检索基础设施故障 | 未捕获，500，且没有错误信封 | `503` + `retrieval_failed` + `trace_id`，细节写日志 |

「失败」与「没有证据」是两件事：向量库不可用时返回 `retrieval_failed`，不是 `insufficient_evidence`。

失败描述由 `src/utils/failures.py::safe_reason` 统一实现：给出异常类型和状态码，不给出可能包含正文的消息。

## 模型名与客户端类型

`LLMClient` 之前无论本地还是云端，都用 `MIMO_MODEL or OPENAI_MODEL`。本地客户端会把云端模型名发给本地服务。

现在按客户端类型分开：本地客户端用 `OPENAI_MODEL`（本地服务提供的模型），云端客户端按上面的成组规则解析。

## 迟到的结果不能提交状态

工具超过自己的时限后，运行时放弃等待，但线程仍在后台跑完。迟到的结果不会被读取，因此不会被提交。

`tests/agent/test_tool_timeout.py` 用一个「超时之后才写世界」的工具证明这一点：运行以 `tool_timeout` 结束，结果列表为空，世界版本没有变化。工具本身不写状态，所有写入都发生在应用层拿到运行结果之后。

## 后续安排

- **D07** 按[架构治理决策](architecture-governance-plan.zh.md#8-决策记录与待确认事项)继续使用云端模型和现有就绪检查。`NLG_MODE` 当前不影响主流程。
- **D04** 当前范围为本机单人使用。工具权限没有身份维度，`PolicyContext` 只有风险级别。

