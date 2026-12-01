# StoryWeaver 架构门禁与启动入口 ADR

状态：已实施（B9 · 2026-12-01）  
关联：[架构治理实施计划](architecture-governance-plan.zh.md)、[模型、配置与失败面契约](model-and-configuration-contract.md)、[用例层](application-use-cases.md)

## 决策摘要

**架构规范写进代码，由测试执行。** 依赖方向、框架归属、包名归属、封装边界和实现唯一性集中写在 `tests/architecture/architecture_contract.py` 一处，由 `tests/architecture/test_architecture_rules.py` 的九条门禁逐条检查，CI 的 `unit` 作业每次都会运行。规范不再是文档里的一段话，而是改不动的一条断言。

**启动器只有一个实现。** 仓库根目录的 `start_project_prod.sh` / `.bat` 是生产启动器的唯一主体；`scripts/start/` 下的同名文件只做参数与退出码转发。评测与数据脚本从文件位置解析项目根目录，不再靠猜。

## 为什么要落成门禁

治理过程中反复出现同一类问题：一条边界在写下时是清楚的，几轮改动之后又被绕过去了。已发生过的具体例子：

1. **框架渗进领域代码。** `apps/api/main.py` 直接 `from qdrant_client import QdrantClient` 并自己创建集合。向量库的字段名、集合命名和维度因此同时出现在 API 边界和检索包里——两处都可能被改到，只有一处被测试覆盖。
2. **私有名被当成接口。** `src/nlu/entity_extractor.py` 的 `_ALL_TYPED_WORDS`、`src/knowledge_graph/relation_extractor.py` 的 `_normalize_type` 被测试和别的包直接引用。下划线表达的「这是包内部决定」在事实上失效了。
3. **新包无人认领。** 任何人都可以在 `src/` 下开一个新目录。它不违反任何现有规则，于是它就安静地长在那里，没有主人、没有边界、没有门禁。
4. **同一件事写了两遍。** `intent_classifier.py` 和 `sentiment_analyzer.py` 各自持有一份逐字相同的模型防御函数；两个评测脚本各自持有一份逐字相同的统计与格式化。修好其中一份，另一份仍然错着，而调用到哪一份由 import 语句决定，不由决定决定。

这三条都不是靠读代码能稳定发现的：违规要同时看多个文件，而且每次看都可能得出不同结论。所以它们必须由机器来查。

## 契约的内容

契约只有一份，在 `tests/architecture/architecture_contract.py`：

| 规则 | 内容 |
|---|---|
| 包依赖方向 | 每个包允许导入哪些包，逐条列出（`ALLOWED_PACKAGE_IMPORTS`） |
| 框架归属 | 每个框架和厂商 SDK 归哪个包所有（`FRAMEWORK_OWNERS`） |
| 禁止的依赖 | 核心不得依赖适配器等方向性禁令（`FORBIDDEN_DEPENDENCIES`） |
| 边界不可内入 | 领域代码不得导入 `apps`、`app`、`scripts`、`tests`（`FORBIDDEN_INSIDE_ARCHITECTURE`） |
| 包名完整性 | 仓库里的每个包都必须出现在契约里 |
| 实现唯一性 | 同一份函数体不得出现在两个生产模块里（`duplicate_implementation_groups`） |

九条门禁分别检查：包集合完整、无循环依赖、依赖方向、框架归属、边界不可内入、禁止依赖、跨包不得使用私有名、没有游离于契约之外的模块、同一语义不得有两份实现。

## 关键判断

**门禁描述现状，不描述理想。** 一条在当前代码树上就失败的规则会训练人忽略它。契约里的每一条都对应今天真实存在的依赖边；新增依赖必须先在契约里登记位置和理由，这本身就是一次架构评审。

**规则用 AST 读，不用正则读。** `import a.b`、`from a import b`、`from a.b import c`、包内相对导入、函数体内的延迟导入，形状各不相同。正则会在其中一种写法上失效，然后给出「没有违规」的错误结论。契约模块用 `ast` 解析，相对导入按文件的包上下文还原成绝对模块名。

**私有名规则统一适用，包括测试。** 测试伸手进私有实现，通常被当作白盒测试的例外。这里没有开这个例外，因为例外一旦允许就会扩散：测试复制私有名，生产代码随后开始依赖测试里的用法。改为给出窄接口更省事——`src/nlu` 暴露 `typed_word(word)` 而不是整张词表，`src/knowledge_graph` 暴露 `normalize_type(raw)` 而不是下划线函数。

**向量库的装配下沉到检索包。** `src/retrieval/bootstrap.py::build_retriever_from_env()` 现在拥有 `QDRANT_URL`、`QDRANT_COLLECTION`、连接超时和集合创建。API 边界只问「环境描述的那个检索器」。集合维度改为取自嵌入器实例本身，维度常量与嵌入器不会再各自漂移。

**实现唯一性只比较函数体，不比较名字。** 协议桩（`...`）、双下划线方法、测试夹具和不足三行的函数体都排除在外：它们本来就该重复。剩下的重复一律报错，报错信息直接给出两处位置。这条规则在加入当天就抓到了上文的第 4 条。

**根目录 `config.py` 留在原处。** 它被 7 个 `src` 包直接依赖，是传统入口的配置权威；API 入口按 `model-and-configuration-contract.md` 的既定决策另有一套装配契约。把 `config.py` 移进 `src/` 会改变全项目的导入路径，属于需要产品确认的迁移（见 D09），本批不做。

## 启动入口

原来有四份生产启动器副本，且每一份的项目根目录都算错一层：

| 文件 | 原问题 | 现在 |
|---|---|---|
| `scripts/start/start_project_prod.sh` | 与根目录副本漂移；`cd` 落在 `scripts/` | 转发到根目录，保留参数与退出码 |
| `scripts/start/start_project_prod.bat` | 同上 | 同上 |
| `scripts/start/start_streamlit.sh` | 根目录算错一层 | 修正 |
| `scripts/start/start_inference_server.sh` | 根目录算错一层；引用不存在的 `scripts/start/local_inference_server.py` | 修正，并指向 `scripts/inference/local_inference_server.py` |
| `scripts/start/start_llama_server.bat` | 根目录算错一层 | 修正 |

文档和 README 里对这些路径的引用仍然有效，因为转发器保留了入口。

评测与数据脚本的 `sys.path` 指向也修好了：8 个脚本原本把项目根目录算成 `scripts/`，每一个都会以 `ModuleNotFoundError: No module named 'src'` 结束。现在它们从文件位置解析根目录。

## 控制台编码

`src/utils/console.py::use_safe_console()` 让标准流把编码不下的字符替换掉，而不是抛异常。此前 `simple_model_eval.py` 在 Windows 默认 GBK 控制台上会因为一个符号直接 `UnicodeEncodeError` 中断整份报告。三个会打印这类报告的评测脚本都接入了它。

## 证据

| 检查 | 结果 |
|---|---|
| 架构门禁 | 9 passed |
| 门禁反证 | 注入 6 类违规（框架越界、新包、循环依赖、越级依赖、禁止依赖、游离模块），6 条门禁全部报错；再注入一份逐字相同的函数体，第 9 条门禁报错并指出两处位置 |
| 全量离线套件 | 见实施计划第 9 节 |
| CLI 脚本 | 6 个脚本均可启动；`run_llm_judge.py`、`simple_model_eval.py` 在无网络下以 API 连接错误结束，不再以导入错误结束 |

## 遗留

- **D09（待产品确认）**：`config.py` 是否移入 `src/`。会改变全项目导入路径，需要兼容评审。
- **D07（待产品确认）**：`NLG_MODE` 仍然没有效果，见 `model-and-configuration-contract.md`。
- 脚本尚未在真实的 macOS 与 Linux 上执行过；本批只验证了路径解析与入口转发，Windows 的 `.bat` 只做了字节级改写。

