# StoryWeaver

**中文 · [English](README.md)**　 [开始游戏](#开始游戏) · [离线演示](#离线演示) · [文档](#文档)

**在这款单人文字冒险里，你决定下一步怎么走，AI 一边续写故事，一边把人物、地点和线索画成关系图。**

Aurelia 把银钥匙对准月门。你会检查门上的刻痕、循着狼嚎走上山脊，还是先问她「上次开门时发生了什么？」写下行动，再看看这一回合多了哪些联系。

游戏在本机运行，每一幕剧情都需要模型服务生成。手边没有模型密钥，也可以先看[离线演示](#离线演示)，了解 Agent 如何提出并记录一次变更。

[![CI](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml/badge.svg)](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 开始游戏

使用 Python 3.11，参考[配置模板](config/.env.example)在仓库根目录准备 `.env`，填好同一服务的 `MIMO_API_KEY`、`MIMO_BASE_URL` 和 `MIMO_MODEL`。已有配置时先看[模型选择规则](docs/design/model-and-configuration-contract.md)，避免覆盖原设置。

在仓库根目录的虚拟环境中安装游戏依赖并启动 Streamlit。首次安装会下载 PyTorch 等较大的依赖。

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

打开 [StoryWeaver](http://127.0.0.1:7860)，输入题材，例如 `fantasy`，点击 **Start New Game**。

![开局页的题材输入框和 Start New Game 按钮](docs/assets/readme/opening.png)

*开局界面，示例题材为 fantasy。*

### 走一条选项之外的路

在 **Branch options** 中选一个行动，或在选项下方写下自己的决定。比如「我把钥匙藏起来，模仿那声狼嚎」。打开 **Fold history by turn**，可以按回合回顾当时的选择和后果。

![左栏显示剧情、三个分支和自由输入框，右栏同步显示世界谱系](docs/assets/readme/play.png)

*虚构的月门故事。窄屏上，关系图排在行动输入框下方。*

### 查清人物和线索的关系

在**世界谱系**中点选 **Aurelia**，查看她持有什么。再依次点选图下方的 **T0** 和 **T1**，就能看到银钥匙和它与主人之间的连线在第 1 回合出现。切换回合只改变视图，游戏进度保持不变。

![时间轴选中 T1，列出新增的银钥匙、荆棘狼、血月及相关连线](docs/assets/readme/graph.png)

*虚构图谱。时间轴依据创建时间、最近一次提及或确认以及状态变更记录展示线索，无法完整还原每个历史时刻。提取的关系可能有误，请对照原文判断。*

### 继续故事或导出全文

在侧栏展开 **Save / Load**，选择存档后点击 **Load Selected Save**。点击 **Download Full Story** 可以下载故事全文。想换题材时，点击 **New Game**，在新故事开始前仍可用 **Resume Current Game** 返回当前游戏。

![侧栏选中 Moon Gate 示例存档，下方有读档和下载故事按钮](docs/assets/readme/save.png)

*虚构存档。导出的文本供阅读，无法用来恢复游戏。*

## 离线演示

终端演示与游戏不共享存档。准备好 Python 3.11，在仓库根目录的干净虚拟环境中运行以下两行。安装依赖需要联网，演示本身无需密钥、数据库或常驻服务。

```bash
python -m pip install -r requirements-api.txt
python scripts/demo/run_agent_demo.py
```

脚本在终端里跑完两个预设回合，打印摘要后退出。它会自动批准添加守门人 Aurelia 的提案，世界版本从 0 变为 1。再提交同一回合时，`same_run_id: True` 表示复用了之前的结果。

![离线演示先等待确认，随后写入世界、重放回合并读取运行记录](docs/assets/readme/agent.png)

*脚本化示例的实际输出节选，分两栏排版。脚本故意用同一个请求键提交不同内容，所以看到 `409 idempotency_conflict` 属于预期结果。*

## 工作原理

```text
单人游戏   行动 → 生成下一幕 → 更新关系图和本地存档
独立 API   请求 → Agent 调用工具 → 提议变更 → 用户确认 → 校验版本并写入
```

游戏根据你的行动续写。独立的 FastAPI 服务还可以查询已发布的世界设定，并记录每次运行的工具调用和结束原因。只有修改世界的提案需要确认。若确认时世界版本已经改变，服务会拒绝过期提案。

## 存档、隐私与重试

- **存储位置**　游戏默认将存档写入 `saves/`。API 默认使用内存，重启后会话消失。
- **模型调用**　本机启动界面仍可能把行动和故事发给配置的服务。**Run Evaluation** 会计算自动指标并调用模型评分，可能产生费用。不要提交密钥或私人存档。
- **重试回合**　API 客户端可用 `Idempotency-Key` 标识同一次行动。处理中重试会收到 `202`。若收到 `turn_outcome_unknown`，先核对运行记录，服务不会自动重跑。

## 离线验证

安装游戏依赖后，用虚构数据检查界面、图谱和存档流程。

```bash
python -m pytest tests/ui tests/kg tests/test_state_manager.py -q
```

安装 API 依赖后，以下命令分别检查架构边界和 Agent 行为。第二条会重新生成评测报告。脚本化场景只能验证运行逻辑，无法衡量故事质量。

```bash
python -m pytest tests/architecture -q
python -m tests.evaluation.agent_behaviour_runner
```

## 文档

| 想了解什么 | 从这里开始 |
| --- | --- |
| 配置游戏 | [Windows](docs/guides/deployment-windows.md) · [macOS](docs/guides/deployment-macos.md) · [图谱操作](docs/design/kg-visualization.md) |
| 了解界面设计 | [玩家需求](PRODUCT.md) · [视觉规范](DESIGN.md) |
| 启动 API | [Swagger、真实模型、SQLite 和 Docker Compose](docs/guides/local-api.zh.md) · [接口、事件与预算](docs/api/platform-contract.md) |
| 理解 Agent | [架构](docs/design/agent-platform-architecture.md) · [写入权限](docs/design/world-contract-and-tool-boundaries.md) · [工具配额](docs/design/tool-budget-by-risk-level.md) · [读取去重](docs/design/tool-read-deduplication-and-local-consistency.md) |
| 排查数据问题 | [回合重试](docs/design/turn-idempotency-contract.md) · [数据库迁移](docs/design/persistence-schema-contract.md) · [设定发布与检索](docs/design/lore-publication-contract.md) |
| 查看评测证据 | [离线行为](docs/reports/evaluation/agent-runtime-evaluation.md) · [真实模型](docs/reports/evaluation/live-model-smoke.zh.md) · [提示词实验](docs/reports/evaluation/prompt-experiment.md) · [评测指南](tests/evaluation/README.md) |
| 参与项目 | [文档索引](docs/README.md) · [项目现状](docs/project/current-state.zh.md) · [CI](.github/workflows/ci.yml) · [贡献指南](CONTRIBUTING.md) · [安全政策](SECURITY.md) · [MIT 许可证](LICENSE) |
