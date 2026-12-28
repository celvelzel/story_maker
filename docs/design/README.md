# Design Documents

This directory contains technical design documents and architecture specifications for StoryWeaver.

## Document Index

### Core Architecture

- [项目现状全景（中文）](../project/current-state.zh.md) — 把这份设计目录里的全部契约翻译成"现在能讲什么、怎么验证"的台账。

- [架构治理实施计划（中文）](architecture-governance-plan.zh.md) — Current dependency and state ownership maps, migration batches, decision log, and verification criteria.
- [应用用例层 ADR](application-use-cases.md) — HTTP 无关的会话、回合与确认用例，事务边界和错误码契约。
- [持久化结构契约 ADR](persistence-schema-contract.md) — 幂等键的作用域、ORM 与 Alembic 的结构一致性门禁和收敛迁移。
- [资料发布与可见性契约 ADR](lore-publication-contract.md) — 文档表是可见性的唯一权威，摄取与清理的顺序边界。
- [世界契约与工具依赖边界 ADR](world-contract-and-tool-boundaries.md) — 世界的词汇、抽取别名与 Agent 写权限的分离。
- [引擎、图谱与界面边界 ADR](engine-graph-ui-boundaries.md) — 图查询与渲染归图所有，界面只调用引擎公开方法。
- [模型、配置与失败面契约 ADR](model-and-configuration-contract.md) — 两个入口的装配点、失败报告口径与 `NLG_MODE` 的实际状态。
- [架构门禁与启动入口 ADR](architecture-gates-and-launcher.md) — 依赖方向与框架归属写成机器可执行的契约；启动器的唯一主体。
- [工具调用审计 ADR（D05）](tool-call-audit-confirmation.md) — 履约范围、数据边界、回滚与待选保留期。
- [回合幂等与占位 ADR（D05 结清）](turn-idempotency-contract.md) — 回合在调用模型前占住幂等键：重复请求返回 202，已完成回合重放，结果不明时不自动重跑。
- [只读工具去重与本地一致性检查 ADR](tool-read-deduplication-and-local-consistency.md) — 同一运行里参数相同的只读调用只执行一次；写工具清空缓存；Agent 的一致性检查只跑确定性层。
- [工具预算与风险级别 ADR](tool-budget-by-risk-level.md) — 读与写各有独立的工具额度；额度用完时以 `tool_budget_exhausted` 结束；写额度为 0 即为只读 Agent。
- **[entity-importance.md](entity-importance.md)** — Knowledge graph entity importance scoring for pruning. Supports three modes: `composite` (default), `incremental`, and `degree_only`.
- **[nlg-local-model-finetuning.md](nlg-local-model-finetuning.md)** — Local LLM integration and fine-tuning deployment plan for the NLG module.
- **[hybrid-nlg-architecture.md](hybrid-nlg-architecture.md)** — Hybrid NLG routing: task-based routing between local Qwen3 and Mimo Cloud API. Controlled by `NLG_MODE` config.
- **[conflict-detection-resolution.md](conflict-detection-resolution.md)** — Multi-layer conflict detection (rule-based + temporal + LLM) and resolution strategies.
- **[sentiment-analysis.md](sentiment-analysis.md)** — Player input sentiment/emotion analysis design (distilroberta + keyword fallback).
- **[kg-summary-modes.md](kg-summary-modes.md)** — KG summary generation modes: flat vs. layered importance-ranked summary. Controlled by `KG_SUMMARY_MODE`.
- **[implementation_plan.md](implementation_plan.md)** — Original implementation planning document.

### Prompt Templates (`prompts/`)

- **[story_opening.md](prompts/story_opening.md)** — System prompt for generating story openings.
- **[story_continuation.md](prompts/story_continuation.md)** — System prompt for continuing the narrative from player input.
- **[option_generation.md](prompts/option_generation.md)** — Prompt for generating branching player choices.
- **[agent_prompt.md](prompts/agent_prompt.md)** — Agent-level prompt design notes.
- **[gen_doc_prompt.md](prompts/gen_doc_prompt.md)** — Prompt template used to generate project documentation.
- **[gen_ppt_prompt.md](prompts/gen_ppt_prompt.md)** — Prompt template used to generate presentation scripts.

### Pipeline Diagram

- **[storyweaver_pipeline.drawio](storyweaver_pipeline.drawio)** / **[storyweaver_pipeline.svg](storyweaver_pipeline.svg)** — Visual system pipeline diagram.

## Design Principles

1. **Modular** — NLU, NLG, and KG modules are independent and communicate through well-defined interfaces.
2. **Graceful Degradation** — All modules support fallback: keyword NLU, rule-based coreference, flat KG summary.
3. **Configurable** — Key model and strategy choices are hot-switchable via `.env` without code changes.
4. **Narrative Consistency** — World state is maintained through the knowledge graph and conflict detection pipeline.
5. **Hybrid Intelligence** — Local model handles creative tasks; cloud API handles structured extraction; routing is configurable per task type.
