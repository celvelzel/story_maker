# StoryWeaver Agent Platform Architecture

状态：冻结的升级 ADR（G0）  
日期：2026-09-19

## 决策摘要

StoryWeaver 保留现有 Streamlit 入口，并新增一个可恢复、有限、可观测的单 Agent Runtime。Runtime 只依赖领域端口和工具注册表，不直接导入 FastAPI、SQLAlchemy、NetworkX 或 Qdrant。

## 模块边界

| 模块 | 负责 | 不负责 |
| --- | --- | --- |
| FastAPI API | HTTP/SSE、schema、请求上下文、错误映射、依赖注入 | Agent 循环、SQL、Qdrant 细节 |
| Agent Runtime | 计划—调用—观察—继续/终止、预算、deadline、确认状态 | 直接访问 NetworkX、FastAPI、ORM |
| Tool Registry | 工具声明、JSON Schema、参数校验、权限和执行入口 | 保存会话、直接持久化 |
| Story Engine | NLU、候选剧情、故事领域计算 | HTTP、数据库、Qdrant、Agent 循环 |
| KG / World State | 当前会话动态事实和版本 | 静态长文档检索 |
| RAG | 静态、版本化、可追溯的世界设定证据 | 直接修改 KG、执行写工具 |
| Persistence | session、message、run、tool call、world state、document 元数据 | 模型调用、Prompt 编排 |
| Qdrant | 向量和检索 payload | 文档版本最终事实来源 |
| Observability | trace、阶段耗时、token、安全摘要和错误分类 | 完整 Prompt、全文资料、密钥 |

## KG 与 RAG

KG 回答“当前故事中现在发生了什么”；RAG 回答“世界设定依据是什么”。二者都通过工具提供给 Agent。RAG 结果不能直接写 KG；状态变化必须形成写工具提案并经过确认。发生冲突时，KG 对当前状态优先，同时保留冲突警告，不覆盖静态来源。

## 同步、异步和事务边界

- API 允许同步提交短回合，也允许 SSE 传送同一 run 的阶段事件。
- 模型、Embedding、Qdrant 等外部调用发生在数据库事务之外。
- 创建 run、写入外部调用摘要、确认写入和完成 run 都使用短事务。
- 写工具确认后，在一个事务中完成 proposal 校验、世界状态写入、ToolCall 结果和版本递增。

## 能力检测与部署

模型适配器在启动或首次调用时检测 tools 能力；不支持 tools 的兼容接口不能被静默当作支持。默认 Docker 镜像只包含轻量 API，不复制本地重模型。PostgreSQL 是 Demo/CI 正式数据库，SQLite 只用于轻量测试；Qdrant 是唯一向量库。

## 替代方案与不选原因

- 不选 LangChain、LlamaIndex、AutoGen、CrewAI：避免第二套抽象和隐式状态，保留可审计的端口边界。
- 不选 Redis：首期不需要额外状态和队列基础设施。
- 不选多向量库：Qdrant 已覆盖向量、payload 过滤和确定性 point id。
- 不把旧 `GameEngine.process_turn()` 直接包装成 Agent tool：该方法会立即修改历史和 KG，无法安全重试。
- 不把所有本地模型打进镜像：镜像体积和部署环境不适合 4 GB 以上模型。

## 非目标

本阶段不实现 Multi-Agent 业务系统、LoRA/QLoRA、OCR、网页抓取、Redis、生产级高并发或未经实测的求职数字。
