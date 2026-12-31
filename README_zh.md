# StoryWeaver

**中文 · [English](README.md)**　 [离线演示](#离线演示) · [开始游戏](#开始游戏) · [文档](#文档)

**写下你的下一步行动，让故事接着走。随时打开关系图，看看谁掌握着线索。**

守门人递来一把银钥匙。你可以开门、查看门上的刻痕，也可以先问她「你到底把什么关在了里面？」

StoryWeaver 适合在本机玩单人文字冒险。想研究 AI 如何改变故事世界，也可以单独运行 Agent 演示，观察一次变更怎样提出、确认和记录。两个入口各自保存进度，不共享存档。

[![CI](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml/badge.svg)](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 离线演示

只想玩故事？直接跳到[开始游戏](#开始游戏)。想先看看 Agent 如何工作，准备好 Python 3.11，在仓库根目录的干净虚拟环境中运行以下两行。安装依赖需要联网，演示本身无需密钥、数据库或常驻服务。

```bash
python -m pip install -r requirements-api.txt
python scripts/demo/run_agent_demo.py
```

脚本在终端里跑完两个预设回合，打印摘要后退出。它会自动批准添加守门人 Aurelia 的提案，世界版本从 0 变为 1。再提交同一回合时，`same_run_id: True` 表示复用了之前的结果。

![离线演示先等待确认，随后写入世界、重放回合并读取运行记录](docs/assets/readme/agent.png)

*脚本化示例的实际输出节选，分两栏排版。脚本故意用同一个请求键提交不同内容，所以看到 `409 idempotency_conflict` 属于预期结果。*

## 开始游戏

游戏需要能生成剧情的模型服务。使用 Python 3.11，参考[配置模板](config/.env.example)在仓库根目录准备 `.env`，填好同一服务的 `MIMO_API_KEY`、`MIMO_BASE_URL` 和 `MIMO_MODEL`。已有配置时先看[模型选择规则](docs/design/model-and-configuration-contract.md)，避免覆盖原设置。

在仓库根目录的虚拟环境中安装游戏依赖并启动 Streamlit。首次安装会下载 PyTorch 等较大的依赖。

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

打开 [StoryWeaver](http://127.0.0.1:7860)，输入题材，例如 `fantasy`，点击 **Start New Game**。

### 走一条选项之外的路

在 **Branch Options** 里选一个行动，或在底部输入框写下自己的决定。比如，门后传来狼嚎时，试试「把钥匙藏起来，模仿那声狼嚎」。想回顾之前的选择，可以按回合折叠对话。

![游戏对话下方出现转动钥匙、检查大门和面对狼三个选项，底部可自由输入](docs/assets/readme/play.png)

*Streamlit 界面截图。对话和分支为虚构示例，用于展示操作方式。*

### 查清人物和线索的关系

打开侧栏的 **Story World Knowledge Graph**，点击 Aurelia 就能查看她所在的位置、持有的物品和敌对关系。拖动底部时间轴，查看早先回合中有哪些人物和线索。

![图谱选中了 Aurelia，详情列出月门、银钥匙和礁狼三条关系](docs/assets/readme/graph.png)

*使用虚构数据单独展开的图谱视图。图谱反映系统提取的关系，可能遗漏或误读剧情。*

## 工作原理

```text
单人游戏   行动 → 生成下一幕 → 更新关系图和本地存档
独立 API   请求 → Agent 调用工具 → 提议变更 → 用户确认 → 校验版本并写入
```

游戏根据你的行动续写。独立的 FastAPI 服务还可以查询已发布的世界设定，并记录每次运行的工具调用和结束原因。只有修改世界的提案需要确认。若确认时世界版本已经改变，服务会拒绝过期提案。

## 存档、隐私与重试

- **继续游戏**　默认存档在 `saves/`。从侧栏 **Save / Load** 读取存档，或用 **Download Full Story** 导出故事文本。API 默认使用内存，重启后会话消失。
- **模型调用**　本机启动界面仍可能把行动和故事发给配置的服务。**Run Evaluation** 会计算自动指标并调用模型评分，可能产生费用。不要提交密钥或私人存档。
- **重试回合**　API 客户端可用 `Idempotency-Key` 标识同一次行动。处理中重试会收到 `202`。若收到 `turn_outcome_unknown`，先核对运行记录，服务不会自动重跑。

## 离线验证

安装 API 依赖后，以下命令分别检查架构边界和 Agent 行为。第二条会重新生成评测报告。脚本化场景只能验证运行逻辑，无法衡量故事质量。

```bash
python -m pytest tests/architecture -q
python -m tests.evaluation.agent_behaviour_runner
```

## 文档

| 想了解什么 | 从这里开始 |
| --- | --- |
| 配置游戏 | [Windows](docs/guides/deployment-windows.md) · [macOS](docs/guides/deployment-macos.md) · [图谱操作](docs/design/kg-visualization.md) |
| 启动 API | [Swagger、真实模型、SQLite 和 Docker Compose](docs/guides/local-api.zh.md) · [接口、事件与预算](docs/api/platform-contract.md) |
| 理解 Agent | [架构](docs/design/agent-platform-architecture.md) · [写入权限](docs/design/world-contract-and-tool-boundaries.md) · [工具配额](docs/design/tool-budget-by-risk-level.md) · [读取去重](docs/design/tool-read-deduplication-and-local-consistency.md) |
| 排查数据问题 | [回合重试](docs/design/turn-idempotency-contract.md) · [数据库迁移](docs/design/persistence-schema-contract.md) · [设定发布与检索](docs/design/lore-publication-contract.md) |
| 查看评测证据 | [离线行为](docs/reports/evaluation/agent-runtime-evaluation.md) · [真实模型](docs/reports/evaluation/live-model-smoke.zh.md) · [提示词实验](docs/reports/evaluation/prompt-experiment.md) · [评测指南](tests/evaluation/README.md) |
| 参与项目 | [文档索引](docs/README.md) · [项目现状](docs/project/current-state.zh.md) · [CI](.github/workflows/ci.yml) · [贡献指南](CONTRIBUTING.md) · [安全政策](SECURITY.md) · [MIT 许可证](LICENSE) |
