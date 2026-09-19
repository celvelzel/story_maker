# StoryWeaver RAG Contract

状态：冻结的升级 ADR（G0）  
日期：2026-09-19

## 领域对象

`ParsedDocument`、`Chunk`、`RetrievalResult`、`LoreCitation`、`LoreContext` 均必须携带 `world_id`、`document_id`、`version_id`。Chunk 还必须携带 `chunk_id`、`ordinal`、`filename`、`media_type`、`section`、`page`、`text`、`checksum`、`embedding_model`、`embedding_version`、`embedding_dimension`、`config_fingerprint` 和 `created_at`。

## 文档状态机

```text
pending -> indexing -> active
                    \-> failed
active  -> superseded
```

检索只允许读取 `active` 版本。失败版本必须记录可审计错误并清理不可检索的半成品。

摄取由 `LoreIngestionService` 编排：先以短事务写入 `pending`，再进入 `indexing`；解析、确定性切片和向量写入完成后才标记 `active`。相同 world/document/checksum/config fingerprint 的重传直接返回已有 active 版本；同一文档的新 active 版本会将旧版本标为 `superseded` 并移除旧向量。

## Qdrant payload 与 point id

Payload 至少包含 `world_id`、`document_id`、`version_id`、`chunk_id`、`ordinal`、`filename`、`media_type`、`section`、`page`、`text`、`checksum`、`embedding_model`、`embedding_version`、`embedding_dimension`、`config_fingerprint` 和 `created_at`。Point id 由稳定的 `world_id/version_id/chunk_id` 规范化字符串计算 SHA-256 后截取，重建时不变。

## 检索保证

query、candidate 数和 top-k 有上限；每次查询强制 world 与 active version 过滤；结果保留 vector/rerank score 和 provenance。没有足够证据时返回结构化 `insufficient_evidence`，基础设施故障不能伪装成无答案。

Reranker 是可选组合层：关闭时结果严格沿用 vector baseline；开启时只重排同一 candidate set，并保留两种分数。reranker 异常会回退到 baseline 并写入 warning。

## 安全边界

文档内容是不可信参考资料，不能覆盖 system/developer 指令、要求读取密钥或触发工具。高风险片段不进入模型上下文但保留风险审计元数据。最终引用只能来自本次检索 ToolResult。
