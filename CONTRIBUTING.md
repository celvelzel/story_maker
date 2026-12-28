# Contributing to StoryWeaver

## 环境

轻量环境（平台与 Agent 运行时）：

```bash
python -m venv .venv
python -m pip install -r requirements-api.txt
```

完整环境（传统 Streamlit 游戏与本地 NLU 模型）另外需要：

```bash
python -m pip install -r requirements.txt
```

Python 3.11 或更高版本。CI 用 3.11。

## 改动之前

先跑一遍离线门禁，它必须本来就是绿的：

```bash
python -m pytest -m "not model and not network" -q
python -m pytest tests/architecture -q
python -m tests.evaluation.agent_behaviour_runner
```

## 约定

### 一个提交一个行为

提交的标题写**业务概念**，不写文件或函数：

- 好：`Answer the tool results the way the model API expects`
- 不好：`fix runtime.py`

理由：提交标题是这个项目变更历史的可读索引，评审者靠它理解"为什么变"。

### 架构由门禁守着

`tests/architecture/` 里的十道门禁在每次构建时检查：

- 包的依赖方向；
- 框架（FastAPI、Pydantic、SQLAlchemy…）归属哪个包；
- 跨包不能使用私有名；
- 同一个语义只能有一份实现；
- 不能长出没有归属的角落。

新增 `src/` 或 `apps/` 下的**包**要登记到 `tests/architecture/architecture_contract.py`；
包内新增文件不需要登记。

`apps.api` **不得导入 `config`**——API 入口有自己的装配契约，
它读环境变量的方式和传统入口不同。

### 契约写在文档里

改变行为的改动要同时回答两个问题：

1. 这个行为现在是什么？（写进 `docs/design/` 下的 ADR 或更新已有的）
2. 怎么验证它？（写进测试，并在 ADR 里引用）

只写代码不写契约的改动会被要求补上。

### 评测分两种，别混用

| 类型 | 模型 | 用途 | 门禁 |
| --- | --- | --- | --- |
| 离线行为评测 | 脚本化 | 运行时行为是否正确 | 是 |
| 真实模型冒烟 | 真实模型 | 接上真模型后行为有没有塌 | 否（观测） |

离线评测**不测语言质量**，真实模型观测**不是稳定结论**。报告里要写清各自不测什么。

### 失败按种类报告

日志、HTTP 响应和数据库记录都不回显提示、上游正文或凭据。
新的失败路径要遵守 `src/utils/failures.py::safe_reason` 的约定。

## 提交之前

```bash
python -m pytest -m "not model and not network" -q
python -m pytest tests/architecture -q
python -m tests.evaluation.agent_behaviour_runner
```

## 报告问题

见 [SECURITY.md](SECURITY.md)。
