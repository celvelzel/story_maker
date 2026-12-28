# StoryWeaver 架构治理实施计划

**评审稿 · 2026-12-01 · 代码基线 `6dd7eb0`**

建议从三个地方入手。先固定现有入口、旧数据和失败路径的行为，再合并界面存档和确认摘要这两处已有双重维护成本的实现，随后处理存储后端之间的事务差异。最大的发布风险集中在“谁有权宣布写入成功”，尤其是世界变更确认和资料版本切换。拆分大文件的优先级排在这些问题之后。

本文件同时是本次治理的进度文件、优化任务池和新增决策的索引。已有的 [平台架构决策](agent-platform-architecture.md)、[资料检索契约](rag-architecture.md) 和 [HTTP/SSE 契约](../api/platform-contract.md) 继续作为评审依据。这里标为“建议”的内容均待实施评审。本次交付到计划为止。

## 1. 盘点范围与证据

| 范围 | 本次已核对 | 实施时要补的证据 |
|---|---|---|
| 仓库与历史 | 基线有 241 个受 Git 管理的文件。读取两个产品入口、主要写入与恢复路径、测试、配置、脚本、CI、迁移及历史决策。对全部 128 个受管 Python 模块做语法树扫描 | 记录实施起点的提交差异、公开 Python 调用、脚本路径、动态装配和运维侧实际调用方 |
| 依赖 | 按模块解析显式绝对和相对导入，含函数内导入；合并重复边，忽略自边，得到 233 条仓库内边。该口径下未发现多模块强连通分量，即相互可达的导入环 | 加入包初始化、动态导入、启动目录、Streamlit 回调及运行期持有关系检查。静态计数仅作定位基线 |
| 历史约束 | `fdba547` 恢复过 UI 样式，`2bdf8c5` 区分刷新和重启，`01045b5` 恢复默认 NLU 加载行为，`8c557d9` 和 `409bc4e` 引入持久化恢复、版本化摄取 | 以当前调用和样本验证这些约束。旧的 [升级前基线](../reports/storyweaver-upgrade-baseline-2026-09-19.md) 有明确时间边界 |
| 测试与环境 | CI 使用 Python 3.11，轻量平台四组测试和默认 SQLite 迁移分别运行。本机原工作区虚拟环境为 Python 3.13.5，探测不到 SQLAlchemy 和 qdrant-client | 在干净环境重新记录通过、失败、跳过、耗时和所需服务。本次未运行 pytest、迁移、服务或真实模型 |
| 资产 | `training/`、模型配置、评测样本、`lib/` 的前端第三方资源、报告、设计文档与课程交付物均在盘点范围 | 按消费者验证资产。模型权重、用户存档、部署数据库、未跟踪的私有配置均未作为静态代码证据 |

## 2. 产品、依赖与模块所有权

玩家通过 Streamlit 开始故事、输入行动、选择分支、查看知识图谱和评估、刷新或载入存档。另一条路径通过 FastAPI 创建会话，让一个有调用预算的 Agent 运行工具、提出世界变更、等待确认，并提供运行记录和世界设定检索。两条路径共享知识图谱的一部分能力，但回合时机、存储寿命、失败语义不同。大量开发者或开发 Agent 可以按模块分工；产品继续使用既有的单 Agent 运行时。

以下箭头表示当前调用或数据依赖。虚线表示恢复、持久化或配置的间接路径。

```mermaid
flowchart TD
    UI["app.py / Streamlit sections"] --> GE["GameEngine / GameState"]
    UI --> EVAL["指标、LLM 评审"]
    UI -.-> SAVE["UI 运行快照、引擎 JSON 存档"]
    GE --> NLP["NLU、NLG、关系抽取、冲突处理"]
    GE --> KG["KnowledgeGraph / NetworkX"]
    GE --> HTML["图谱 HTML 渲染"]
    GE -.-> SAVE
    NLP --> CLIENT["传统模型客户端 / Settings"]
    HTTP["FastAPI create_app 及路由"] --> RT["AgentRuntime"]
    RT --> MODEL["AgentModel"]
    RT --> REG["ToolRegistry / PolicyContext"]
    REG --> WORLD["WorldStateGateway"]
    WORLD --> KG
    REG --> LORE["LoreRetriever"]
    HTTP --> ING["LoreIngestionService"]
    ING --> LORE
    LORE --> IDX["内存向量索引 / Qdrant"]
    HTTP --> UOW["存储事务 / UnitOfWork"]
    ING --> UOW
    UOW --> DB["内存状态 / SQLAlchemy"]
```

| 代码所有者 | 当前公开入口、消费者 | 建议责任边界与依赖方向 |
|---|---|---|
| `app.py`、`src/ui/` | Streamlit 重跑入口，聊天、侧栏、评估、主题 | 页面持有控件、眼前的展示状态和动作回调。页面只调用游戏、评测、存档能力。保留按钮键、布局、提示、折叠和重跑时机 |
| `src/engine/` | `GameEngine.start_game/process_turn/save_game/load_game`、`TurnResult`，UI、评测脚本与测试调用 | 引擎拥有一次回合的顺序、状态变更和策略。世界网关拥有 Agent 读写版本校验。渲染和文件格式通过现有公开入口提供兼容结果 |
| `src/nlu/`、`src/nlg/` | 指代、意图、实体、情绪；故事和选项生成 | 各自拥有模型加载、降级和任务输出。提示词实现位于 NLG 等具体任务；训练提示、设计示例与运行时提示分别标明消费者 |
| `src/knowledge_graph/` | 图、关系抽取、冲突、可视化；引擎、网关、评估及侧栏消费 | 图定义动态事实、时序、序列化和读查询。抽取负责容错归一；写工具独立限制允许的操作。逐步收回外部读取 NetworkX 内部字段的知识 |
| `apps/api/` | `apps.api.main:app`、可注入的 `create_app`、HTTP schema | 装配处选择具体模型、检索器与存储。路由解析请求和映射错误；跨多个仓库的回合、确认事务归应用用例 |
| `src/agent/` | `AgentRuntime.run`、`AgentModel.complete`、`ToolRegistry`、工具 schema | Runtime 管预算、终止和事件；Registry 管模型可见声明、验证和权限。工具通过上下文取得有限能力，不能决定调用者身份或自行批准写入 |
| `src/persistence/`、`alembic/` | `UnitOfWork` 及仓库协议、内存/SQL 实现、ORM、历史修订 | 数据库修改通过仓库，应用用例决定提交边界。ORM 表达目标 schema；已发布修订表达升级历史。两者用实库比较约束 |
| `src/retrieval/` | 解析、切片、索引、检索、重排、来源引用；资料 API 和只读工具调用 | 摄取协调版本；检索负责世界范围、候选、排序和引用；向量库保存可重建的索引。静态设定不能改写动态世界 |
| `src/evaluation/`、`tests/evaluation/`、`scripts/eval/` | `full_evaluation`、`judge`、质量闸门、离线/真实评测工具 | 指标公式归评测模块；基准用例和判定规则归相应测试；脚本装配实验并写报告。比较前须记录预测来源 |
| `config.py`、`src/utils/api_client.py`、启动/部署入口 | 传统配置与兼容模型客户端、根目录和 `scripts/start/` 启动器、Docker、Compose | 按运行入口读取配置，SDK 连接留在适配器。区分传统生成、工具调用、独立裁判。每种 OS 每个启动职责只维护一个主体 |
| `scripts/data/`、`scripts/inference/`、`training/`、`models/`、`lib/`、报告 | 数据生产、OpenAI 兼容本地推理、量化训练、模型元数据、浏览器资源和历史成果 | 保持离线工具指向运行库的单向依赖。按 CLI 参数、数据字段、资源加载路径划界；历史报告与第三方代码不参加应用层格式化 |

按包聚合的补充边：`src.ui → engine/evaluation/knowledge_graph/config`，`engine → nlu/nlg/knowledge_graph/utils/config`，`agent → engine`，`persistence → agent`，`retrieval → persistence/agent`。后两条分别包含运行契约复用和时间函数导入。优先处理泄漏具体实现的依赖；仅因跨包使用一个稳定类型而另建公共层，会增加查找成本。

## 3. 状态所有权与兼容面

| 状态或规则 | 权威写入点或拟定所有者 | 副本、作用域及迁移必须证明的行为 |
|---|---|---|
| 故事进度、历史、回合统计 | 传统游戏中的 `GameState` 与引擎 | UI 的 user/assistant 消息是展示投影，有长度上限和开场保留规则。旧存档使用 player/narrator 与 text；恢复、生成选项及评测各自需要的字段要单测 |
| UI 会话恢复 | 拟由 `src/ui/state_manager.py` 集中定义字段与投影，`engine/runtime_session.py` 负责既有文件协议 | 区分 `runtime_session.json` 元数据、`runtime_engine.json` 引擎快照和手动归档；保留 active 标志、路径、缺省值和关闭清理行为。普通读档会重建展示并可能重新生成选项 |
| 动态世界与版本 | 传统路径的 `KnowledgeGraph`；API 的持久事实为 `WorldStateRecord.snapshot/version`，网关验证候选修改 | 会话记录中的 world_version 是已提交世界版本的投影，同一事务内更新。KG JSON 的格式版本与业务世界版本分别演进 |
| 每回合 KG 摘要 | 引擎内 `_turn_cached_summary` | 应用 KG 更新前后的失效时机与关闭缓存的行为应一致。展示 HTML 是派生结果，旧 `TurnResult.kg_html` 有调用方 |
| 回合执行、消息与回放 | Runtime 产生 `AgentRun`、事件与结果；应用一次持久化结果，仓库按 session/key 查重 | 区分首次返回的响应快照、确认后的最新 run 状态、SSE 事件回放。`response_payload` 内有事件；不能修改旧 ID、重放模型或无声重写历史 |
| 写工具提案 | Registry 固定工具风险；提案参数和摘要绑定一次确认；应用用例执行同意、拒绝或过期 | 旧确认含 canonical_arguments、摘要、到期时间和 expected_world_version。验证同一摘要算法及旧行可恢复。审批、世界修改、状态投影为一个提交单位 |
| 文档版本与检索 | 文档仓库记录版本状态；向量条目是索引投影，检索器返回有来源的证据 | 版本 ID 来自 world/document、内容摘要和切片配置；现有 Chunk 默认 active，检索按 payload 过滤。必须证明失败/未激活版本不可见、旧 active 仍可读 |
| 配置、权限和用量 | 旧入口 `Settings`；API 工厂另读运行环境；`PolicyContext` 和工具定义管理操作权限 | 配置、模型连接、单次回合预算、进程内 token 计数和用户身份各有作用域。业务 user_id 和 world_id 不能当作已验证身份 |
| 评估和产物 | 指标实现、版本化基准样本、原始实验输入输出 | UI 评分缓存、测试生成报告、历史项目结果用途不同；测试在临时目录写输出，基线更新走独立评审 |

## 4. 优化任务池与规范偏离

证据分为 **已见**（可直接定位代码或调用）与 **待测**（具体影响需在运行中证明）。P0 项阻碍契约判断或涉及多份状态的一致性，P1 项有具体的重复维护和耦合成本，P2 项等触发条件出现后再排。批次名对应第 5 节。

| ID / 优先级 | 证据、真实消费者与分歧 | 建议去向 |
|---|---|---|
| T01 P0 | **已处理** B0 建立了可复现基线，报告落在 `docs/reports/architecture-governance-baseline-2026-12-01.md`：分层测试、依赖边界与重依赖清单全部入册。CI 原本把不同性质的运行混在一起，现拆成 `unit`（架构门禁 + 用例层 + 平台域）、`legacy`、`migration`、`postgres`、`qdrant` 五个作业，各自声明依赖与可选择性；直接实例化 fastcoref 的探针已加 `model` + `network` 标记，不再混进离线门禁 | 探针入口保留，`tests/nlu/test_fastcoref_direct.py` 仍可手工运行；离线门禁与真实服务门禁的边界已写进基线报告与 CI 作业声明 |
| T02 P1 | **已处理** B1 把存档投影收敛到 `src/ui/state_manager.py`：新游戏、行动与评测三条真实路径都改为调用它，`app.py` 与 `ui/sections/evaluation.py` 中的两份重复实现（连同 `app.py` 的 `_SAVE_META_EXCLUDE`、`_runtime_save_dir`）已删除，恢复侧不再逐字段手读 | 写入方唯一；`tests/test_state_manager.py` 固定了 payload 键集、写入顺序与「无引擎时不落盘」 |
| T03 P1 | **已处理** B1 查清了根因并留下实证：`src/ui/state_manager.py` 的 `_DEFAULTS` 含可变列表/字典，初始化原先直接赋值，现改为 `copy.deepcopy`（第 67 行），每个会话拿到互不共享的默认值对象。原先「`app.py` 持有 process_action、chat 再取出」的隐式耦合改为 `process_action` 归 `src/ui/sections/chat.py` 所有、写入统一走 `state_manager` | 会话隔离由 `tests/test_state_manager.py::test_initialize_state_gives_every_session_its_own_defaults` 固定；首轮重跑与控件触发次数同批用例覆盖 |
| T04 P1 | **已处理** B2 让两端共用一种摘要算法：权威实现是 `src/agent/contracts.py::proposal_digest`，`apps/api/main.py` 的私有重算副本已删除，提案产生方与验证方现在调用同一处。JSON 空格、编码、排序的差异不再是隐性风险 | 黄金摘要固定值已锁定持久化格式，兼容向量留在用例层，跨后端写入不再依赖各端自己的 JSON 拼装 |
| T05 P1 | **已处理** B3 已分离装配与用例：私有 `_MemoryState` 改为公开 `InMemoryState` 与工厂；回合与确认事务迁入 `src/application/`；API 不再访问 `world.kg` | 文档摄取与检索可见性仍留在 API 路由，归 B5 |
| T06 P0 | **已处理** 结构漂移已修（ORM 单列唯一删除、指纹门禁、收敛修订 0004）；三个后端的行为分歧已修：内存补上撤销日志与幂等唯一，SQLite 改为 `BEGIN IMMEDIATE`，竞争失败者返回 409 | 同键并发的重复模型费用与进行中语义仍待 D05 |
| T07 P0 | **已处理** B5 已把可见性判据收敛到文档表：摄取改为「写向量 → 短事务发布 → 事务外清理」，读者按已发布版本集合过滤，过滤下推到向量库内部；失败版本可重试（同一版本号复用记录），清理失败只记 warning | 部分 upsert、进程中断、替换失败后的可见性和重试差异已在 `tests/retrieval/test_publication.py` 逐项覆盖；并发发布的胜者规则见 [资料发布与可见性契约](lore-publication-contract.md) |
| T08 P1 | **已处理** ToolContext 已改为具名字段（`world_id`、`retriever`），检索能力用 agent 侧声明的 `LoreSearch` 协议约束。Qdrant 已实测：point_id 的 64 位 hex 被真实服务以 400 拒绝，`client.search` 在 1.20 客户端已不存在——该路径此前从未工作过，故改为 UUID 点 id 与 `query_points` 无数据迁移成本 | 客户端 1.20.0 对服务端 1.12.5 会打印版本兼容告警，受支持的版本配对与已有集合的 ID 变化转 D06 |
| T09 P1 | **已处理** 三套词汇已分别显式表达：世界的词汇（`settings`，可配置）、抽取器的别名、Agent 的写权限（工具策略，固定字面量）。新增可识别实体不再自动扩大写权限；写入一个图存不下的类型会被拒绝，不再静默降级成 `unknown` | [世界契约与工具依赖边界 ADR](world-contract-and-tool-boundaries.md)；`tests/agent/test_world_write_policy.py` 6 例固定 |
| T10 P1 | **已处理** 图查询与渲染已归图所有（`entity_keys` / `entity_names` / `entity_records` / `render_html`），引擎与侧栏不再访问 `kg.graph`；侧栏只调用 `engine.kg_summary()` / `render_graph_html()` / `regenerate_options()`。`load_game` 原先在恢复策略之前就建好冲突解决器，**存档里的冲突解决策略从未生效**，现已改为先恢复策略再重建解决器，并补回被丢弃的 `importance_mode` / `summary_mode` | [引擎、图谱与界面边界 ADR](engine-graph-ui-boundaries.md)；`tests/engine/test_engine_save_load.py` 5 例 |
| T11 P1 | **已处理（记录）** 两个入口的配置表已写进 ADR。实测：**运行时没有任何地方调用 `get_client_for_task`**，故事、选项、关系抽取、冲突仲裁和评测全部直接用 `llm_client` 单例（云端），因此 `NLG_MODE` 当前不产生任何效果。公共文档已对齐此行为；启用路由将改变使用的模型和费用，转 D07 | [模型、配置与失败面契约 ADR](model-and-configuration-contract.md)；本地客户端曾把云端模型名发给本地服务，已按客户端类型分开 |
| T12 P1 | **已处理** 失败报告统一由 `src/utils/failures.py::safe_reason` 实现：日志、HTTP 与记录都只报种类、状态码和大小，不回显提示、上游正文或凭据。上传失败改为固定文案 + `trace_id`（细节留在记录和日志）；检索基础设施故障返回 `503 retrieval_failed`，不再表现为「没有证据」 | `tests/utils/test_failure_reporting.py` 6 例、`tests/api/test_api.py` 2 例、`tests/agent/test_tool_timeout.py` 2 例 |
| T13 P1 | **已处理** 根目录与 `scripts/start/` 各有一对近似生产启动脚本；嵌套脚本从自身目录上移一级，实际落在 scripts 目录，后续按相对路径启动 app。已改为：根目录启动器是唯一主体，`scripts/start/` 下同名文件只转发参数与退出码；`start_streamlit.sh`、`start_inference_server.sh`、`start_llama_server.bat` 的根目录已修正，推理启动器指向真实存在的 `scripts/inference/local_inference_server.py`。8 个评测/数据脚本原先把根目录算成 `scripts/`，每一个都会以 `No module named 'src'` 结束，现改为从文件位置解析 | 文档与 README 引用的路径仍有效（转发器保留入口）。macOS/Linux 上未实机执行过，只验证了路径解析与转发 |
| T14 P2 | **已处理（记录）** theme.py 786 行、graph.py 810 行、game_engine.py 725 行；`lib/` 是第三方 JS/CSS，UI 还依赖 Streamlit 选择器。B7 与 B9 以具体修改点与兼容视图为触发器处理了真实的耦合问题，本轮没有出现「某项业务变更必须同时改多个文件」的证据，因此不为行数指标拆分 | 触发条件已写定：将来若同一业务变更被证明需要跨多个文件同步修改，再按当时暴露的边界提取模块 |
| T15 P1 | **已实施** 每次工具尝试以系统事件 UUID 保存脱敏摘要，审计随回合事务提交 | 内存、SQLite、PostgreSQL 共用用例，历史数据通过迁移保留。保留期政策见[审计 ADR](tool-call-audit-confirmation.md) |
| T16 P2 | **已实施** 两个评测脚本复用同一套首选项回合执行、自动指标和裁判评分流程，并修复 KG 开关组的展示与胜负计算 | 保留两个 CLI、实验工况和 JSON 字段。用固定假引擎与裁判校验执行路径；真实模型样本用于重新量测质量，不属于代码迁移前提 |
| T17 P1 | **已处理** 架构规范此前只存在于文档：`apps/api/main.py` 直接 `from qdrant_client import QdrantClient` 并自建集合（框架渗进边界）、`_ALL_TYPED_WORDS` / `_normalize_type` 等私有名被跨包使用、`src/` 下新开目录不受任何约束 | B9 把规范写成机器可执行的契约：`tests/architecture/architecture_contract.py` 存唯一权威，`tests/architecture/test_architecture_rules.py` 八条门禁逐条检查，CI `unit` 作业每次运行。见 [架构门禁与启动入口 ADR](architecture-gates-and-launcher.md) |
| T18 P1 | **已处理** 逐字相同的实现散在多处：`intent_classifier.py` 与 `sentiment_analyzer.py` 各持一份模型防御函数；两个评测脚本各持一份统计与格式化；四个测试文件对同一契约重复了同一批用例。另有一个无调用方的平行实现：`src/evaluation/consistency_eval.py::evaluate_consistency` 自己重跑冲突检测器算一致性率，与 `metrics.consistency_rate`（由 `engine.turn_conflict_counts` 喂入）公式相同 | B10 收进 `src/nlu/model_runtime.py::TransformerModelMixin` 与 `src/evaluation/benchmark.py`，重复用例每条只留一个归属文件，`consistency_eval.py` 删除。判定用 AST 比对函数体，不靠行数；新增第 9 条门禁防止重复实现回流 |

## 5. 分批实施与验收

每个编号是一组可交付成果。若包含不同风险，按下列子批独立提交。每个实现提交都带相应的调用方迁移、删除和验证。只有基线、测试隔离等本身可交付的工作可以先单独合入。默认顺序 **B0 → B1 → B2 → B3 → B4 → B5 → B6 → B7 → B8 → B9**；依赖更少的批次可在表明写入范围后调整顺序。

### B0 · 建立可复现的行为基线

1. 在实施起点按当前 SHA 建 worktree；对 CI 的 Python 3.11 轻量安装、传统 ML 安装、脚本使用的 Python 分别列依赖。用干净环境、不含真实凭据的配置和临时数据目录运行。先读顶层探针再做全量收集。
2. 记录每个接口的方法、实际状态码、请求头、错误体、响应字段，保存规范化的 OpenAPI 及真实 HTTP 样例。整理 SSE 已存事件及没有 events 的旧 run。固定工具 schema、状态/终止原因枚举，固定中文和嵌套参数的旧提案摘要。
3. 以合成的旧格式文件/数据库建立夹具：v1 KG、普通归档、活跃与非活跃恢复、缺可选字段的快照、旧 run、未决确认、0001/0002 中已有行的数据库。记录开局、行动、选项、评测、刷新和加载的调用次数及结果。加入拒绝、过期、旧版本冲突和解析失败。
4. 让已有质量报告测试输出到临时目录。具有模块顶层 UI、模型或网络行为的探针改为显式入口；确认文档/调用方后保留其运行办法。离线测试可独立运行和收集。重模型、真实服务、模型质量单列。
5. 验收：在干净检出可复现测试清单；每个失败注明提交、入口、依赖、是否阻断对应批次。已有缺陷进入任务池，用可重复样例描述，不把旧缺陷直接立为永久行为规范。

### B1 · 统一 Streamlit 存档投影与状态初始化

- **选择。** 两个持久化函数有同样的文件、副作用顺序和字段。优先把“保存当前 UI 与引擎”放入已有 state_manager，底层继续使用 runtime_session 的路径及序列化函数。单设通用 SessionService 会把 Streamlit、旧归档和平台数据库三种寿命混在一起。
- **迁移。** 同一提交迁移新游戏、行动完成和评测完成；清除两处私有函数及无用导入。并排比对恢复读取的字段、默认值和可变值初始化。普通归档加载单独保留生成选项、清空评估和展示重建行为。第二个独立提交再迁移隐藏回调，验证后删除 session 中的函数对象。
- **验收。** 同一输入的新旧 JSON 键值一致；评测后刷新恢复最新评测；浏览器刷新、正常退出再开、手动选择归档各自走正确分支；两个模拟会话互不污染，点击一次只发生一次引擎动作。保留视觉样本和控件键。两份文件之间的崩溃一致性若需新格式，登记待确认。

### B2 · 让提案产生与验证共用一种摘要算法

- **选择。** 给现有提案契约增加计算或验证摘要的能力即可。全局 hash 工具会把文档校验、块 ID 和提案绑定三个不同协议绑在一起。
- **迁移。** 固化旧实现的已知输入/输出，再迁移 `update_world_state` 及审批入口。保留 `exclude_none`、Unicode、键排序、默认字段、JSON 分隔符及十六进制输出。删掉 HTTP 私有 hash 和工具内的副本。
- **验收。** 用旧代码产出的持久提案跨进程验证；分别验证改参拒绝、旧版本冲突、拒绝、过期和重复审批。用旧摘要固定值作独立参照，避免测试两端同时调用新函数而漏报格式变化。

### B3 · 提取有业务含义的 API 用例

- **选择。** 按“提交回合”“处理确认”提取独立于 HTTP 的调用，参数只需已有模型、世界、检索能力和 UoW 工厂。单纯拆路由文件仍会让事务分散；每个表外包一层 service 则会重复仓库接口。
- **子批。** ① 在现有 persistence 包提供共享内存 UoW 的公开构造方式，API 停止导入私有状态。② 迁移提交回合的读取、外部调用、结果落库以及消息/事件映射。③ 迁移审批/拒绝/过期的事务。每一步保持入口可运行，删除已迁出的闭包逻辑。简单读取路由仅在确有重复时合并。保留 `create_app(...)` 注入及默认 ASGI 对象。
- **验收。** 纯用例测试与 TestClient 端到端使用相同正常入口；检查旧响应、trace、SSE、头部和错误状态。检测模型调用前读事务已退出，确认提交包含全部必要投影。旧 run 的历史 response 与审批后的最新状态分别断言。T15 仅按第 8 节决策落地。

### B4 · 统一跨后端的事务和幂等契约

- **第一批先测。** 用同一套仓库/用例契约跑内存、SQLite 文件及临时 PostgreSQL。覆盖提交、显式回滚、异常退出、中途失败、同时同意/拒绝、相同初始世界版本的两次写入、同会话同 key 重放、不同会话同 key。分别记录最终消息数、世界版本、确认状态以及模型调用数。
- **后端取舍。** 对内存事务比较“事务工作副本加受控发布”与“复用 SQLite 内存后端”。以外部可观察行为、并发隔离、测试速度及独立内存演示契约决定；优先局部修复。工作副本不能以整库后写覆盖其他会话。SQL 使用自己的事务语义；验证行锁、竞争异常和回滚后可继续使用。串行只执行一次不能证明并发只执行一次。
- **结构漂移。** 分别经 `create_all` 与 Alembic 到 head 建库，检查幂等唯一范围、索引及空值规则。将查询契约与实库指纹对表。单独处理模型声明，如现场已有全局唯一约束，先出数据影响和独立迁移 ADR；历史修订保持可重放。
- **并发边界。** 分别统计模型被调用几次、数据库成功提交几次。现有回合先退出读取事务，再调用模型，最后另开事务写结果。保留这条边界。若要在模型执行前预留 run，需先确定进行中返回值、进程中断恢复和重试语义。
- **验收。** 失败中途没有半个世界更新；竞争最多一次生效；重启后同键回放一致；不同后端对已定义契约给出相同结果。有差异的状态码、重复模型费用及 schema 操作分别留证，不能由 ORM 测试替代部署数据库验收。

### B5 · 让资料的检索可见性服从文档版本

- **选择。** 优先验证“先写确定性向量 → 短事务发布当前版本 → 按已发布版本检索 → 事务外清理旧向量”。单把删除动作挪出事务不能解决新块默认可见的问题。先比较将 active ID 作为向量查询过滤条件与读取候选后核实版本的方案；后者还须处理旧候选占满 top-k 导致漏召回。以正确性和有界查询成本选最小方案。
- **迁移。** 先用可控索引模拟每一个失败点；再将上传、搜索 API 与 Agent 只读工具接到同一版本可见性规则。独立构造的纯内存 retriever 仍支持现有离线调用。保持版本 ID、chunk ID、引用、过滤范围、重排失败回退和既有 payload 可读。能确认清理完成后才移除旧发布流程。
- **验收。** A 成功、替换 B 失败时 A 完整可见；索引半成、提交失败、旧块清理失败、重启后重传均不会暴露非 active 内容；跨 world 无结果；只有真正成功发布的版本可供引用。并发发布必须有明确的胜者规则。分别用内存索引和与 Compose 相同版本的 Qdrant 验证 upsert/search/delete、point_id、维度及客户端兼容性。
- **回退。** 用临时数据或版本化测试集合重演，无权把生产集合用于试验。凡涉及持久 ID、重建已有索引或不可逆清理，登记操作成本和恢复方案，另行决定。

### B6 · 收口世界契约和工具依赖

- **选择。** 在知识图谱的实际所有者附近定义稳定默认词汇。KG 的可配置类型、抽取器别名和 Agent 可写子集分别显式表达；新增可识别实体不能自动扩展可写权限。先验证现有 settings 覆盖、旧图 unknown、关系字段和工具 JSON Schema。
- **迁移。** 将网关的快照读/恢复封装在拥有图实现的一侧，迁移 API 对 `world.kg` 的访问。为实际需要的检索能力和世界范围提供明确类型；对现有 ToolContext 构造和第三方注入点先查调用，再迁移或保留带契约测试的入口。对只有一种内部调用且无信息隐藏的转发层做删除测试。
- **验收。** 工具 schema、权限、默认时限、错误、只读不修改及批量失败不改图的契约稳定；变更 KG 词汇不会改变工具写入权限。API 适配器不再自行解释 NetworkX 快照细节。保持 RAG 只读。

### B7 · 缩小传统引擎、UI 与图谱的耦合

- **顺序。** 先比较 start、turn、手动读档、自动恢复所需的图查询和渲染。先迁移名字/状态等重复读取，再迁移存档解析和策略恢复；需要时才提取能独立验证的一段回合逻辑。按一次业务变化一个提交。
- **选择。** 维持 `GameEngine` 作为调用入口。保留现有 `TurnResult` 包含 HTML 的契约，内部可以注入渲染能力。与其给每个 NLU/NLG 步骤再加接口，优先用现有组件和确定性的生成器固定顺序。
- **验收。** 初始 NLU 默认加载与显式延迟路径、开场、指代/意图、冲突解决、选项数量、摘要缓存次数、自动/手动保存、旧图时序和读档后首回合均有证据。对恢复 resolver 时序或策略变更导致的剧情差异，先与修复预期对齐，再单独提交。UI 视觉和第三方资源路径在原入口核验。

### B8 · 配置、模型边界、错误与可观测性

- **配置。** 先写表记录键、所有者、默认、空字符串、环境覆盖及外部费用；分别测试传统 Settings、API 工厂、Compose 和评测裁判。让每个入口有一个装配点。模型名缺省在传统路径为 mimo-v2-flash、在 API 工厂为 gpt-4o-mini；传入空值另测。跨进程相同的变量名允许有不同入口契约。
- **调用。** 用假客户端记录生成故事、选项、关系抽取、裁判和 Agent 分别调用哪个适配器、用哪种超时和重试。传统 JSON 修复、调用计数、Agent 工具协议独立验证。将确有重合的装配逻辑移到所有者；若删除路由器或启用它会影响文档承诺或外部调用，转待确认。
- **失败。** 建立“错误产生处 → 可重试性 → UI/HTTP/SSE → 日志和数据库”对照表。超时线程可能在返回后继续运行，验证迟到结果不能提交状态；工具声明 retryable 不等于自动重试。用合成标记验证日志、错误和 trace 不回显凭据、提示、上游正文，保留阶段、trace_id、耗时和安全原因。不要把检索基础设施失败呈现为没有证据。
- **验收。** 在无服务、假服务、现有允许的配置三组下比较路由与降级。逐个迁移调用方后删除重复读取和格式化；可观测字段改变涉及客户端或历史审计时走单独的兼容评审。

### B9 · 启动、评测、UI 规范及长期门禁

- **启动脚本。** 每个 OS 选一个已校准项目根目录的主体，原文档入口作参数/退出码转发。Windows、POSIX 的进程管理规则分开维护。用临时项目目录和假可执行程序捕获 argv、cwd、日志路径、端口及失败退出；真实启动只用隔离服务，避免碰现有端口和进程。
- **评测/数据/训练。** 对比评测脚本的输入、指标、输出 schema 和 case 顺序，仅合并相同语义。保存独立裁判、KG 开关对照和质量门禁各自口径。在临时小样本上校验数据工具、CLI 和训练数据加载；保留既有训练/量化入口。缺权重的路径注明前置条件。
- **UI 与文档。** 主题 token 的所有者为 `src/ui/layout/theme.py`；先检索各 section 重复的实际样式，再用截图和交互基线决定收口。保留曾回退的布局、Streamlit 选择器、PyVis 资产和历史课程交付。中英文入口文档引用同一契约和命令源，避免复制整个规范。
- **验收。** 加入第 6 节中已证实有效的规则；同一个问题只留一个能发现它的主要门禁。审查特殊兼容代码（如 fastcoref/transformers 补丁）的实际版本和调用。能证明无消费者或有替代的部分才删除。

### B10 · 收口同一语义的多份实现

- **范围。** 只处理"同一语义在同一代码库里有两份以上逐字相同的实现"，且删除副本不改变任何可观察行为。用 AST 比对函数体（去掉文档串后一致）来判定，不靠行数或人工印象。
- **NLU 模型防御。** `intent_classifier.py` 与 `sentiment_analyzer.py` 各自持有一份相同的版本告警、状态重置和输入过滤。收进 `src/nlu/model_runtime.py::TransformerModelMixin`，两个类继承它。兼容性说明中"新 NLU 模块必须继承或实现 `_filter_model_inputs` 模式"因此有了具体可继承的对象。
- **评测统计。** `run_eval_benchmark.py` 与 `run_kg_on_off_benchmark.py` 各自持有一份相同的百分位、延迟统计、默认指标、指标名清单和数字格式化。收进 `src/evaluation/benchmark.py`；两个脚本各自的实验编排、报告结构和参数保持原样。
- **重复用例。** 四个测试文件对同一契约的用例逐字重复（KG 基础契约、抽取器基础契约、共指解析基础契约、NLU 生命周期）。每条契约保留一个归属文件，其余删除；同一文件内被删用例所属的类按剩余职责改名。
- **平行实现。** `src/evaluation/consistency_eval.py::evaluate_consistency` 自己重跑冲突检测器算一致性率，与 `metrics.consistency_rate`（由 `engine.turn_conflict_counts` 喂入）公式相同，全库无调用方。删除该模块，同步更新引用它的三处文档。
- **验收。** 逐字相同的判定用 AST 比对；删除后既有测试与脚本 `--help` 必须仍然通过；被删除的用例在归属文件里仍然存在。

## 6. 验证矩阵与机器约束

| 闸门 | 执行方式 | 生效条件及证据 |
|---|---|---|
| 轻量平台 | 干净 Python 3.11，安装 `requirements-api.txt`，运行 `python -m pytest tests/agent tests/retrieval tests/api tests/persistence -q` | 现有 CI 主路径；增加 B2–B6 的契约样例。留 commit、Python、依赖版本及完整失败摘要 |
| 传统游戏 | 传统依赖环境下从 `tests/engine`、`tests/kg`、`tests/nlu`、`tests/nlg`、`tests/utils`、`tests/performance`、`tests/evaluation` 选离线组；收集隔离后再跑全套 `python -m pytest -q` | 先验证 tests 的导入副作用，再启用 model/network/integration 分类。假模型的确定性、缓存调用次数与真实生成质量分开报告 |
| 持久化 | 临时 SQLite 和 PostgreSQL 各跑 `python -m alembic upgrade head`；从旧修订带数据升级，与 ORM 创建结果对比。用独立连接同步发起事务 | B4 需 PostgreSQL 的锁和实际约束证据。迁移测试使用专属 DATABASE_URL；回退测试用副本 |
| 索引 | 假索引故障注入 + 临时真实 Qdrant 集合上的同一组摄取/查询案例 | B5 记录 client/server 版本、请求结果和旧版本可见性。直接返回 fake 结果不能关闭真实服务验收 |
| UI/启动 | 页面按开局→行动→选项→评测→刷新→手动载入走一遍；脚本从仓库外目录调用，依赖假进程或测试端口 | 对比控件键、状态投影、渲染与旧 JSON；每种 OS 独立记录实际覆盖情况 |
| 结构 | **已实施**：标准库 AST 的定向检查，覆盖不同导入写法，测试其能捕获故意加入的违规边；必要时引入定向类型检查 | 契约在 `tests/architecture/architecture_contract.py`，门禁在 `tests/architecture/test_architecture_rules.py`，CI `unit` 作业每次运行。已禁止新环、基础域直接导入 FastAPI/Streamlit/SQLAlchemy/Qdrant、核心依赖适配器、跨包使用私有名、契约外的游离模块，以及同一语义存在两份实现。组合入口、ORM、具体适配器、协议桩与测试夹具按职责豁免 |
| 日志与兼容性 | 规范化 HTTP/OpenAPI 和工具 schema 差异、固定摘要、v1 存档/Pydantic 数据往返、带合成标记的日志捕获 | 过滤动态时间和 UUID 时另测它们的格式与跨记录关联。不得通过更新快照悄悄接受字段删除、权限扩大或存档变化 |

**分层执行。** 每次提交先跑本批夹具和最近消费者，合并前跑所有受影响路径；改变持久事务或向量适配器的批次必须通过相应真实后端。类型/lint 先覆盖改动模块及稳定边界；建立已知例外清单并限制新增。比起固定文件行数，更应观察某项业务变更需要修改几处规则、几个无关调用方和多少历史样本。

首个实施者可从下面三个相互独立的用例开始。命令均在 worktree 根目录运行，结果填回第 9 节，所需依赖按上表准备。

```shell
python -m pytest tests/engine/test_runtime_session.py -q
python -m pytest tests/agent/test_registry_and_world.py tests/api/test_api.py -q
python -m pytest tests/retrieval/test_ingestion.py tests/persistence/test_repositories.py -q
```

第一组是 B1 的文件协议起点，仍需补从评测按钮和回合动作写档的验收。第二组已有顺序审批和重启案例，B2 再补旧摘要固定值。第三组已有成功替换及解析失败案例，B4/B5 需补跨事务竞争和部分写入失败。每次扩展都对应一项现有测试无法辨识的回归。

## 7. 每轮工作办法、并行边界与回退

1. **选题。** 记录 ID、基线 SHA、责任模块、全部消费者、已知外部契约和回退点。按证据比较“维持现状”“就地合并”“提取能力”至少两种可行路径。删除一层后若规则消失，可删；若相同规则会扩散到多个调用方，应由该模块接住。
2. **固定行为。** 先在变更前运行特征测试或保存输出。对需纠正的偏差写清现状和目标，加入能区分两者的样例。没有可验证证据的破坏性改变进待确认。
3. **迁移和删旧。** 在隔离 worktree 内按责任路径改动，以 `rg`、语法树、文档、脚本和正常入口核对消费者。导入零引用是线索；动态调用、CLI、历史数据和测试注入都要核对。保留的兼容入口列出调用者、测试和退出条件。
4. **独立视角复审。** 实现完毕后另作一次只读审查，从旧消费者、旧数据、失败和竞争反向检查 diff；记录问题和复验结果。可由不同维护者在评审时完成。单人执行时区分“自复核”与“他人已审”。只在当次任务获得明确授权后才调度多个开发 Agent。
5. **合入单位。** 每个可用子批独立 commit，标题写明被简化的业务概念。工作记录保存测试命令、结果、未验环境、删除项与回退点。已有目录默认就地演进。
6. **回退。** 纯代码批次回退该提交并重跑同一基线。改变持久状态前准备备份、旧读者验收和恢复演练；已发生外部模型调用、确认写入或索引发布时，按 run/版本核对并恢复状态，避免盲目重放。数据库兼容修订、旧索引清理单独批准后排期。

| 未来可并行的工作面 | 所有权 | 汇合条件 |
|---|---|---|
| 传统 UI 与平台提案 | B1 持有 UI 状态及 app；B2 持有提案协议和两个 hash 调用点 | B0 固定夹具后可独立。B2 和 B3 都可能改 API 文件，先合 B2 或约定串行 |
| 平台用例、持久化与检索 | B3 持有应用用例；B4 持有仓库/UoW；B5 持有摄取/检索 | 共享 `ports.py`、API 注入参数、迁移号由一位集成负责人串行合并。接口先用消费者测试固定 |
| 图谱、传统引擎与模型 | B6 持有工具/网关；B7 持有引擎；B8 持有模型装配、日志 | 涉及词汇、`config.py` 或 UI 入口时明确唯一写入方；运行 B1/B2 的旧数据夹具 |
| 工具链 | B9 持有启动器、评测 CLI 及最终 CI 规则 | 测试目录和门禁改动与对应模块同批校验。每批从最新集成点复验，无需共用可写数据或密钥 |

## 8. 决策记录与待确认事项

| 决策 | 状态 | 建议、依据与重新开启条件 |
|---|---|---|
| D01 保留双产品入口及单 Agent 运行时 | 已有决策 | 平台 ADR 和实际调用支持两条路径。适合并行开发表现在模块责任与验证，不引入产品多 Agent 编排 |
| D02 恢复文件、世界快照与资料索引各有所有者 | 沿用既有契约，拟补齐实现 | 三类数据寿命、兼容面和副作用不同。B1/B4/B5 分别验收 |
| D03 优先就地合并重复实现 | 建议采纳 | 摘要和 UI 快照都有两处真实消费者；API 的事务用例才值得独立接口。新增目录需要能指出它隐藏的复杂度 |
| D04 身份与多租户 | 已确认，仅本机使用 | 保持单人、本机使用。成员访问、对外开放、登录和多用户权限隔离均延期 |
| D05 并发回合与审计 | 已结清 | 同一请求仍在执行时，重复提交直接返回「处理中」（HTTP 202），不启动第二次模型调用；同键不同内容返回 409；已完成请求沿用结果重放；结果不明时不自动重跑。见[回合幂等与占位 ADR](turn-idempotency-contract.md)和[审计 ADR](tool-call-audit-confirmation.md) |
| D06 部署及迁移 | 纳入排期，日期待定 | 旧库兼容迁移已实现。确定合适窗口后，先确认实际使用的数据源、备份和回退方式，再用副本演练。实际 Qdrant 版本配对及历史向量随演练核查 |
| D07 模型路由与就绪状态 | 已确认，继续使用云端模型 | 保持当前云端调用流程，本轮不启用本地模型或混合路由。就绪检查继续沿用当前配置检查，依赖探测延期 |
| D08 会话与文档发布范围 | 多人存档原则已确认；功能延期 | 将来如支持多人，每人的存档默认仅本人可读写。多用户存档隔离、旧存档归属迁移和并发上传排序都只列为远期计划，现有本机存档及发布行为继续使用 |
| D09 根目录 `config.py` 的归属 | 已确定，保留既有入口 | 根配置继续作为传统入口权威。当前门禁固定依赖方向。搬迁会增加兼容成本，且没有会因搬迁获益的调用方 |

### 下一步计划

当前仅记录计划，以下两项在后续实施轮次推进。

1. **重复回合请求（D05）。** 已结清，见 B16 与[回合幂等与占位 ADR](turn-idempotency-contract.md)。同一会话中相同的请求仍在处理时，重复提交返回 `202 Accepted` 与持有该请求的 `run_id`，不启动第二次模型调用；同一请求标识对应不同内容返回 `409 idempotency_conflict`；已完成的请求沿用结果重放；明确的失败允许客户端用同一个键重试，租约过期后下落不明时返回 `409 turn_outcome_unknown` 且不自动重跑。审计记录仍随数据库保留，现阶段不增设自动清理。
2. **数据迁移（D06）。** 确认本机实际使用的数据库、需要保留的数据和是否存在历史向量，备份后在副本上演练升级及回退，核对旧数据仍可读取。根据演练结果安排合适窗口，实际迁移日期待定。

多人登录、权限和个人存档隔离，以及同时上传同一资料时的版本排序，保留在 D04/D08 作为远期计划。近期工作以本机单人使用和现有云端模型流程为范围。

## 9. 进度与收敛条件

| 记录项 | 当前状态 | 实施后填写 |
|---|---|---|
| 计划与静态地图 | 完成，基于 `6dd7eb0`；已核对历史和关键调用方 | 实施开始时记下与此提交的差异 |
| B0 行为基线 | 已完成，见 [基线报告](../reports/architecture-governance-baseline-2026-12-01.md)；轻量环境 326 passed / 2 skipped，平台 32 passed，迁移到 head | B1 起每批追加"最近门禁"结果 |
| B1 UI 存档投影 | 已完成：`state_manager` 成为唯一写入方，两份重复实现与隐藏回调已删除 | 契约测试 `tests/test_state_manager.py`；payload 键集、默认值隔离、写入顺序已固定 |
| B2 提案摘要 | 已完成：摘要算法收敛到 `contracts.proposal_digest`，API 私有副本已删除 | 黄金摘要固定值锁定持久化格式；新增改参拒绝、过期、拒绝三类负向用例 |
| B3 API 用例 | 已完成：装配与用例分离。`src/application/` 拥有会话、回合与确认用例及其事务边界，API 只做请求解析与错误映射 | 用例测试 16 例（`tests/application/`）、API 回归 12 例；平台门禁 59 passed，全量离线 362 passed；[用例层 ADR](application-use-cases.md) |
| B4 跨后端契约 | 已完成：结构漂移与行为契约都收敛。幂等键按会话唯一，ORM 与修订一致；三个后端对同一组场景给出相同结果 | 9 场景 × 3 后端 = 27 例通过；真实 PostgreSQL 16 容器验证；并发用例连续 8 轮稳定；[持久化结构契约 ADR](persistence-schema-contract.md) |
| B5 资料可见性 | 已完成：文档表是可见性的唯一权威，摄取按「写向量 → 短事务发布 → 事务外清理」执行；Qdrant 适配器按真实服务契约修复（UUID 点 id、`query_points`、版本过滤） | `tests/retrieval/test_publication.py` 7 例 + API 3 例 + 真实 Qdrant 10 例通过；CI 增加 qdrant 作业；[资料发布与可见性契约 ADR](lore-publication-contract.md) |
| B6 世界契约与工具依赖 | 已完成：世界的词汇、抽取器别名、Agent 写权限三者分别显式表达；快照读写归网关所有；工具上下文改为具名字段与协议 | `tests/agent/test_world_write_policy.py` 6 例；包级导入图 14 个包 0 环；[世界契约与工具依赖边界 ADR](world-contract-and-tool-boundaries.md) |
| B7 引擎与界面边界 | 已完成：图查询与渲染归图所有；侧栏只调用引擎公开方法；读档先恢复策略再建解决器，修好「存档里的冲突解决策略从未生效」 | `tests/engine/test_engine_save_load.py` 5 例；legacy 门禁 308 passed；[引擎、图谱与界面边界 ADR](engine-graph-ui-boundaries.md) |
| B8 模型、配置与失败面 | 已完成：两个入口的配置表入册；失败报告统一由 `safe_reason` 实现，不回显提示与上游正文；空模型名退回默认；检索故障不再伪装成「没有证据」；超时工具的结果不会提交状态 | `tests/utils/test_failure_reporting.py` 6 例 + API 2 例 + `tests/agent/test_tool_timeout.py` 2 例；[模型、配置与失败面契约 ADR](model-and-configuration-contract.md) |
| B9 启动脚本、工具链与门禁 | 已完成：生产启动器收敛到根目录唯一主体，`scripts/start/` 改为转发；5 个启动脚本与 8 个评测/数据脚本的项目根目录解析修正；评测脚本在 Windows GBK 控制台不再因 UnicodeEncodeError 中断；架构规范写成机器可执行的契约并接入 CI | 架构门禁 8 passed；反证实验注入 6 类违规（框架越界、新包、循环依赖、越级依赖、禁止依赖、游离模块）全部被门禁拦下；全量离线 421 passed / 12 skipped；真实后端平台门禁 142 passed；6 个 CLI 均可启动，`run_llm_judge.py` 与 `simple_model_eval.py` 在无网络下以 API 连接错误结束而非导入错误；[架构门禁与启动入口 ADR](architecture-gates-and-launcher.md) |
| B10 收口同一语义的多份实现 | 已完成：NLU 两个模型加载器的模型防御收进 `src/nlu/model_runtime.py::TransformerModelMixin`；两个评测脚本逐字相同的统计与格式化收进 `src/evaluation/benchmark.py`；4 个测试文件对同一契约的重复用例各留一个归属文件；无调用方的平行实现 `consistency_eval.py` 已删除；新增第 9 条门禁禁止同一语义存在两份实现 | AST 比对函数体，生产代码中跨模块重复函数体为 0；门禁 9 passed，反证实验注入一份逐字相同的函数体后第 9 条门禁报错；全量离线 409 passed / 12 skipped（较 B9 少 13 条重复用例、第 9 条门禁补回 1 条，契约覆盖不变）；真实后端平台门禁 143 passed |
| 预算与停止条件 | 本次预算边界为计划交付；未来实施预算尚未指定 | 每批后记已用时间及环境成本；预算耗尽时标明可恢复的下一步 |

每轮更新本表和任务池。结项需同时满足：高价值条目已有唯一责任人和实现，废弃调用已迁移，兼容入口有消费者证据；全量扫描无新增未批准导入环；关键规则受可运行门禁约束；真实服务、旧数据和用户入口的验收结果可追溯。外部决定或测试环境仍缺时，对应项保留“待确认/未验”，可以结清其他已验证批次。连续复查只剩缺乏真实收益的拆分时，记录停止原因，不为行数指标继续改动。

### 本轮结项状态

B0 到 B16 的可实施治理已完成。D04–D08 的后续安排见[决策记录与待确认事项](#8-决策记录与待确认事项)和[下一步计划](#下一步计划)。以下条目已结清。

| 条目 | 结项结果 |
|---|---|
| D09 `config.py` 的归属 | 已结清，保留根目录配置权威与现有导入约束 |
| D05 重复回合请求 | 已结清，见 B16 与[回合幂等与占位 ADR](turn-idempotency-contract.md) |
| T15 工具调用落库 | 已结清。已接入回合事务，并以同一测试验证内存、SQLite 和 PostgreSQL |
| T16 评测编排合并 | 已结清，共享回合流程并修正开关报告。历史数据不用于声称新模型质量 |

T14 以触发条件结清：当某项业务变更被证明需要同时改动多个文件时，再按它当时暴露出的边界提取模块；本轮没有这样的反复改动责任被证明，因此不为行数指标拆分 `theme.py` / `graph.py` / `game_engine.py`。

同时，合并回主分支后在主检出上复验发现两处问题，均已修正并独立提交：

1. **门禁的源文件发现读到了嵌套 checkout**（`534a507`）。第 9 条门禁会遍历仓库根目录下的每个 Python 文件，而本项目把分阶段改造的 worktree 放在 `.worktrees/`，因此每个模块都被看成存在两份。现在遍历在带自己 `.git` 的目录处停下（worktree 与 clone 都是这样），而不是按目录名列排除。
2. **一个 NLU 用例的结果取决于本机磁盘**（`4f0d1e9`）。`auto_load_nlu=False` 的语义是「延迟到首次 `process_turn` 再加载」，但旧用例期望首轮后仍然未加载，这只在本机没有训练好的 checkpoint 时才成立。已用同一提交前的源码在主检出复现，确认不是本轮治理引起的回归；现在用例显式指向一个不存在的路径，并断言规则回退这个本意。

满足的结项条件：高价值条目已有唯一实现，废弃调用已迁移或删除，兼容入口有消费者证据；全量扫描 14 个包 0 环、0 份跨模块重复实现；十条门禁检查（九条架构规则 + 一条源文件发现范围的回归测试）受可运行门禁约束并已接入 CI；真实 PostgreSQL 与 Qdrant、旧存档、用户入口（Streamlit 与 FastAPI）的验收结果可追溯。

合并后在主检出上的最终复验：架构门禁 **10 passed**；全量离线 **410 passed / 12 skipped / 1 deselected**（主检出含本地训练好的模型，这一点已随上述第 2 条修正结清；与工作树的 409 相比多的 1 条是新增的门禁回归用例）；真实后端平台门禁 **129 passed**（PostgreSQL 16 + Qdrant，CI `unit` 作业范围）。

B11 完成了[工具调用审计](tool-call-audit-confirmation.md)。契约测试覆盖成功、失败、回合重放、确认后记录不再增加、重复模型调用 ID 和回滚。剩余事项见上表，按各自的产品、运维或实测前提推进。

B12 补齐测试存档隔离。全量回归期间观察到传统引擎用例在检出目录生成 `saves/fantasy_latest.json` 和回合快照。测试统一将默认存档目录指向每个用例的临时路径，继续验证自动保存，避免覆盖开发者存档。

B11–B12 最终验证（2026-12-01）：真 PostgreSQL 16 与 Qdrant 1.12.5 的联合回归为 **448 passed / 1 skipped**，跳过的是可选 fastcoref。PostgreSQL 空库迁移、SQLite 和 PostgreSQL 的带数据往返迁移均通过。存档隔离专项为 **17 passed**，检出目录已有测试存档的哈希未变化。本机 Qdrant 客户端 1.19.1 与服务端 1.12.5 仍报告兼容性警告，运行的契约用例全部通过，版本配对仍由 D06 跟踪。

B13 修复旧 SQLite 库仍可能保留的全局幂等约束。0006 只重建确有旧约束的表，保留历史行和会话级唯一索引。命名与未命名两种旧约束均有回归。现场库结构与迁移窗口仍由 D06 跟踪。

B14 结清 T16。KG 对比报告按实际工况展示指标、裁判得分与胜负。通用评测和 KG 对比共享首选项会话流程，保持各自的配置、报告结构及失败回退。依赖真实模型的质量重测属于独立实验。

B15 对齐公共参考和当前配置行为，标记历史混合路由设计，确认根配置继续保留。产品范围和实施安排见[下一步计划](#下一步计划)。
| B16 回合幂等占位 | 已完成：回合在调用模型前先占住幂等键。重复请求返回 `202` 与持有该请求的 `run_id`，不再触发第二次模型调用；同键不同内容返回 `409 idempotency_conflict`；已完成请求重放快照；明确失败可用同一个键重试；租约过期后下落不明返回 `409 turn_outcome_unknown` 且不自动重跑；未预期错误统一为 `500 internal_error` 信封 | 用例测试 `tests/application/test_turn_reservation.py` 6 例、跨后端契约新增 2 例（含两个并发请求只触发一次模型调用）、API 测试 `tests/api/test_turn_idempotency.py` 4 例；全量离线 448 passed / 13 skipped；无新迁移，两个新字段存在既有 `payload` JSON 内；[回合幂等与占位 ADR](turn-idempotency-contract.md) |
| B17 评审可复现性 | 已完成：新增端到端演示脚本与离线行为评测，让评审者一条命令看到完整链路，并让运行时行为有可复现的数字 | 演示脚本 `scripts/demo/run_agent_demo.py` 离线跑通建会话→工具→确认→写世界→幂等重放→trace；行为评测 `tests/evaluation/agent_behaviour_runner.py` 10 场景 100% 通过，报告 `docs/reports/evaluation/agent-runtime-evaluation.md` 写明不测什么；门禁测试 `tests/evaluation/test_agent_behaviour.py`；CI 新增 `demo` 作业；亮点清单 `docs/project/agent-project-highlights.zh.md` 逐条对应代码与验证命令；全量离线 450 passed / 13 skipped |
| B18 真实模型链路 | 已完成：修复工具结果回传不符合提供方协议的问题；回合预算可配置并与占位租期绑定；模型设置按组解析；live 模式拒绝退回离线演示模型；新增真实模型冒烟观测与一页项目卡 | 协议修复 `src/agent/runtime.py` + `src/agent/contracts.py::openai_tool_calls`，第二轮请求带 assistant `tool_calls` 与 `tool_call_id`，协议测试 `tests/agent/test_tool_message_protocol.py` 5 例；行为评测新增"工具结果回到模型"场景，11 场景 100% 通过；预算与租期 `apps/api/main.py::build_runtime_budget`，不满足"预算 + 15s < 租期"直接拒绝启动，测试 `tests/api/test_run_budget.py` 11 例；模型设置成组解析 `src/utils/api_client.py::resolve_api_target`，测试 `tests/utils/test_model_configuration.py` 7 例；live fail-closed `apps/api/main.py::model_is_live`；真实模型观测 `tests/evaluation/agent_live_canary.py`，三模型对照见[真实模型链路观测](../reports/evaluation/live-model-smoke.zh.md)；全量离线 488 passed / 13 skipped；新增 MIT LICENSE 与[一页项目卡](../project/agent-project-card.zh.md) |
| B19 运行时提示的对照决策 | 已完成：用对照实验决定运行时提示的去留。提示契约由 `ToolRegistry.schemas()` 生成工具清单，提示只约束行为不放宽权限；`AgentRun.prompt_version` 记录版本；`AGENT_RUNTIME_PROMPT` 显式开关，**默认关闭**。24 次真实调用的对照显示两变体的行为正确性完全一致（终答率 67% vs 67%、到达确认 33% vs 33%），唯一差别是提示让模型少调 0.5 次工具，而代价是每次调用多一段输入 token、实测总耗时多 35%，因此默认不给 | 对照脚本 `tests/evaluation/agent_prompt_experiment.py`（3 场景 × 4 次 × 2 变体），报告 `docs/reports/evaluation/prompt-experiment.md`；提示契约测试 `tests/agent/test_runtime_prompt.py` 12 例；[提示契约 ADR](agent-runtime-prompt-contract.md)；全量离线 518 passed / 13 skipped |
| B20 工具成本与调用边界 | 已完成：同一次运行里参数相同的只读工具调用只执行一次，命中时复用结果并把 `tool_call_id` 重新绑定到本次调用；写工具永远不走缓存，且执行后清空缓存；Agent 的一致性检查隔离为本地确定性层，不再发任何网络请求，故事主流程的模型辅助仲裁保持不变。这是一次**能力削减**，已在 ADR、CHANGELOG、项目卡与面试问答里写明 | 去重实现 `src/agent/runtime.py`，测试 `tests/agent/test_read_deduplication.py` 7 例；分层实现 `src/engine/world_state_service.py` + `src/knowledge_graph/conflict_detector.py::check_all(include_llm=...)`，测试 `tests/engine/test_consistency_layers.py` 4 例；行为评测新增 `the_same_read_is_executed_once` 场景并把步数预算场景改成四个不同查询，12 场景 100% 通过；[去重与本地一致性检查 ADR](tool-read-deduplication-and-local-consistency.md)；全量离线 529 passed / 13 skipped，架构门禁 10 passed |
| B21 工具预算按风险级别 | 已完成：工具预算不再是一个池子，读调用与写提议各有独立额度；额度在执行之前检查，用尽时以新的具名终止原因 `tool_budget_exhausted` 结束，错误带上 `risk_level`/`budget`/`spent`；缺省额度与从前完全一致（读跟随步数上限、写为 1），写额度设为 0 即为只读 Agent。同一批还把仓库 `.env` 的读取收敛到一处（`src/utils/env_file.py`），API 服务在启动时读它，而测试进程不继承开发者的提供方配置 | 额度实现 `src/agent/runtime.py`，终止原因 `src/agent/contracts.py::TerminationReason`，装配 `apps/api/main.py::build_tool_budgets`；测试 `tests/agent/test_runtime_budget.py` 7 例、`tests/api/test_run_budget.py` 新增 4 例（含 1 个参数化）、`tests/utils/test_env_file.py` 9 例、`tests/demo/test_env_file.py` 1 例；行为评测新增 `the_tool_budget_is_spent_with_a_reason_of_its_own` 场景，13 场景 100% 通过；[工具预算与风险级别 ADR](tool-budget-by-risk-level.md)；全量离线 546 passed / 13 skipped，架构门禁 10 passed |

| B22 文档与现状对齐 | 已完成：把散落在 README、亮点清单、项目卡、面试问答、升级计划里的数字与口径统一到当前实测值（离线 546 passed / 13 skipped、行为评测 13 场景、CI 7 个作业、十二种具名终止原因），新增《项目现状全景》作为唯一入口，并给原版 API 参考加上适用链路的范围说明，避免把两条链路混讲 | 《项目现状全景》`docs/project/current-state.zh.md`；README（双语）；`docs/project/agent-project-highlights.zh.md`、`docs/project/agent-project-card.zh.md`、`docs/project/interview-notes.zh.md`、`docs/project/resume-upgrade-plan.zh.md`；`docs/api/API_REFERENCE.md`；`docs/README.md`；`docs/design/README.md`；`CHANGELOG.md` |

B13–B15 最终验证（2026-12-01）：PostgreSQL 16 空库升级到最新修订通过；真实 PostgreSQL 与 Qdrant 1.12.5 的联合回归为 **452 passed / 1 skipped**，跳过的是可选 fastcoref。架构和评测专项 **35 passed**，两个评测 CLI 均通过帮助入口检查。现场生产库和真实模型质量未在本批重测。
