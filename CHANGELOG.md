# Changelog

本项目按"一个行为一个提交"记录。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号参考 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

### 修复
- 工具结果回传不符合提供方的工具调用协议：第二轮模型请求缺少 assistant 的 `tool_calls`
  与 `tool_call_id`，多数兼容服务会返回 400。真实模型在此之前无法完成一个回合。
- 演示脚本现在读取仓库根目录的 `.env`，已导出的环境变量仍然优先。
  之前只有 Streamlit 入口读 `.env`，FastAPI 路径和演示脚本必须先手工导出。
- 回合时间预算的缺省值从 30 秒提高到 180 秒，占位租期从 120 秒提高到 240 秒。
  实测一个带 reasoning 的真实模型跑完一轮要 97 秒（三次模型调用），
  旧的预算会让回合在模型答完之前以 `total_timeout` 结束。

### 新增
- 回合预算可配置：`AGENT_MAX_STEPS`、`AGENT_TOTAL_TIMEOUT_SECONDS`，
  并在装配时校验预算必须短于幂等占位租期。
- 模型设置按组解析：地址决定用哪一组，凭据不跨组。
- live 演示模式在提供方不可用时拒绝退回离线演示模型。
- 真实模型冒烟观测脚本与三个模型的对照记录。
- 运行时提示契约（`AGENT_RUNTIME_PROMPT`），默认关闭。
- 一页项目卡、面试问答、MIT 许可证。

## [0.1.0] - 2026-12-28

### 新增
- 回合幂等占位协议：幂等键在调用模型之前被占住，重复请求返回 `202` 且不产生第二次模型调用，
  同键异内容返回 `409`，下落不明返回 `409 turn_outcome_unknown` 且不自动重跑。
- 端到端演示脚本与离线可复现的 Agent 行为评测（11 个场景）。
- 架构门禁增至 10 道，CI 增加演示作业、真实 PostgreSQL 与真实 Qdrant 作业。
- 项目亮点清单：每条主张对应代码位置与验证命令。

[未发布]: https://github.com/celvelzel/story_maker/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/celvelzel/story_maker/releases/tag/v0.1.0
