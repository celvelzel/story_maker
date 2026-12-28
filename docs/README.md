# StoryWeaver Documentation

All project documentation is organized in subdirectories by topic.

## Directory Layout

| Directory | Contents |
|---|---|
| `api/` | Internal module API reference |
| `design/` | Architecture design docs, prompt templates, pipeline diagrams |
| `fixes/` | Bug fix reports and troubleshooting guides |
| `guides/` | Deployment and usage guides |
| `reports/` | Evaluation, optimization, and test reports |
| `project/` | Reviewer and interviewer facing material: current state, project card, highlights, interview notes and the upgrade plan |
| `final_submit/` | Final report and presentation script (academic submission) |

---

## ⭐ Quick Navigation

### 🚀 Getting Started

- **[Zero-to-Hero Deployment](guides/zero-to-hero-deployment.md)** — Full setup guide for all platforms including llama.cpp local inference.
- **[Local Model Startup](guides/local-model-startup.md)** — Quick-start for the llama.cpp server.

### 📖 Core Reference

- [Technical Route](guides/technical-route.md) — NLU/NLG/KG architecture and fallback policies
- [API Reference](api/API_REFERENCE.md) — Module APIs, data structures, configuration

### 🖥️ Platform Deployment

- [Windows Deployment](guides/deployment-windows.md)
- [macOS/Linux Deployment](guides/deployment-macos.md)
- [CPU Inference Guide](guides/CPU_INFERENCE.md)

### 🧪 Testing & Evaluation

- [Agent Runtime Evaluation](reports/evaluation/agent-runtime-evaluation.md) — 离线可复现的 Agent 运行时行为评测：工具选择、写权限策略、终止原因与幂等代价
- [Prompt Comparison Experiment](reports/evaluation/prompt-experiment.md) — 运行时提示的 A/B 对照实验：用数据决定加不加
- [Live Model Smoke Observation](reports/evaluation/live-model-smoke.zh.md) — 真实模型下的一次链路观测，含三个模型的行为对照
- [Live Canary](reports/evaluation/live-canary.md) — 真实模型冒烟观测结果（观测，不是门禁）
- [Automated Test Report](reports/test-results/automated_test_report.md) — NLU/NLG/KG test results
- [KG On/Off Benchmark](reports/test-results/kg-on-off-report.md) — Generation quality with/without KG
- [Tri-Config Comparison](reports/evaluation/tri-config-comparison.md) — API vs. local vs. hybrid

### 🔧 Fixes & Troubleshooting

- [DistilBERT Tokenizer Fix](fixes/distilbert-tokenizer-fix.md)
- [LLM JSON Truncation Fix](fixes/llm-json-truncation-fix.md)
- [FastCoref Fix](fixes/fastcoref-fix.md)
- [FastCoref Activation Analysis](fixes/fastcoref-analysis.md)
- [DistilBERT Compatibility Fix](fixes/distilbert-compatibility-fix.md)
- [DistilBERT Troubleshooting](fixes/distilbert-troubleshooting.md)

### 📐 Architecture & Design

- [Current State, in one pass](project/current-state.zh.md) — 项目现状全景：21 项能力的台账，每项带代码位置、验证命令与边界
- [One Page Project Card](project/agent-project-card.zh.md) — 一页项目卡：定位、简历句、复现命令与已知边界
- [Project Highlights](project/agent-project-highlights.zh.md) — 每条主张的代码位置与验证方式
- [Resume Grade Upgrade Plan](project/resume-upgrade-plan.zh.md) — 从"能跑"到"简历级"的批次、验收标准与不做的事
- [Interview Notes](project/interview-notes.zh.md) — 面试问答：每个设计决策的动机、备选方案与局限
- [Runtime Prompt Contract](design/agent-runtime-prompt-contract.md) — 运行时提示契约：对照实验的结果与"默认关闭"的决定
- [Read Deduplication & Local Consistency](design/tool-read-deduplication-and-local-consistency.md) — 只读工具去重与本地一致性检查：运行内按参数指纹去重、Agent 检查不再发网络请求
- [Tool Budget by Risk Level](design/tool-budget-by-risk-level.md) — 工具预算按风险级别分配：读与写各有额度，额度用完时以具名原因结束

- [Entity Importance Scoring](design/entity-importance.md)
- [Hybrid NLG Architecture](design/hybrid-nlg-architecture.md)
- [KG Summary Modes](design/kg-summary-modes.md)
- [Conflict Detection & Resolution](design/conflict-detection-resolution.md)
- [Sentiment Analysis Design](design/sentiment-analysis.md)
- [NLG Local Model Fine-tuning](design/nlg-local-model-finetuning.md)

### 📈 Knowledge Graph

- [KG Optimization Report](reports/optimization/kg-optimization.md)
- [NLU & KG Improvement Report](reports/optimization/nlu-kg-improvement.md)
- [Runtime Persistence](reports/optimization/runtime-persistence.md)

### 🤖 Local Model Integration

- [Local Inference Integration](reports/local-model/local-inference-integration_2026-03-27.md)
- [Local Model Tuning Report](reports/local-model/local-model-tuning_2026-03-27.md)
- [NLG Local Model Fine-tuning Plan](design/nlg-local-model-finetuning.md)

### 📝 Prompt Engineering

- [Agent Prompt Design](design/prompts/agent_prompt.md)
- [Story Opening Prompt](design/prompts/story_opening.md)
- [Story Continuation Prompt](design/prompts/story_continuation.md)
- [Option Generation Prompt](design/prompts/option_generation.md)

### 📅 Changelog

- [Changelog](reports/changelog/) — Auto-generated update changelogs
