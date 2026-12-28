# StoryWeaver

**[English](README.md) | [中文](README_zh.md)**

[![CI](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml/badge.svg)](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

StoryWeaver is an interactive text adventure for local, single-player use. Open **Streamlit** to play a story, or use **FastAPI** to exercise the separate single-agent runtime and inspect its decisions.

```text
    player / client
          │
          ▼
  ┌────────────────┐   parse requests · map errors · stable error envelope
  │    apps/api    │   FastAPI
  └────────────────┘
          │
          ▼
  ┌────────────────┐   sessions · turns · confirmations · transaction boundaries
  │ src/application│
  └────────────────┘
          │
          ▼
  ┌────────────────┐   finite loop · tool registry · policy · audit
  │    src/agent   │
  └────────────────┘
          │
          ▼
  ┌────────────────┐          ┌────────────────┐
  │   src/engine   │          │  src/retrieval │
  │ world (version) │          │  lore (project) │
  └────────────────┘          └────────────────┘
          │
          ▼
  ┌────────────────┐
  │ src/persistence│  SQLAlchemy · Alembic · memory / SQLite / PostgreSQL
  └────────────────┘
```

## What this project demonstrates

The interesting part of this repository is not the story generator but the
agent runtime around it. Each row below is a decision with a written
contract, a machine-checked gate and a test behind it.

| Capability | What it means in practice | Where to read it |
| --- | --- | --- |
| A finite agent loop | The model may call tools, but the runtime ends the turn and names the reason: `final_answer`, `max_steps`, `unknown_tool`, `model_error`, `tool_timeout`, … | [agent platform architecture](docs/design/agent-platform-architecture.md) |
| Write permission is not vocabulary | The agent may only write allowlisted entity and relation types, and every write waits for a human confirmation | [world and tool boundaries](docs/design/world-contract-and-tool-boundaries.md) |
| The world has a version | Every write carries the version it was based on; a stale write is refused instead of silently overwriting | [persistence schema contract](docs/design/persistence-schema-contract.md) |
| Retrieval has one authority | The document table decides what is visible; the vector index is only a projection of it | [lore publication contract](docs/design/lore-publication-contract.md) |
| Turns are idempotent | The key is claimed before the model runs, so a duplicate request answers `202` instead of paying for a second call | [turn reservation ADR](docs/design/turn-idempotency-contract.md) |
| The tool budget is allocated by risk level | Reads and writes have quotas of their own; a spent quota ends the turn with a reason of its own (`tool_budget_exhausted`) instead of borrowing the step reason | [tool budget ADR](docs/design/tool-budget-by-risk-level.md) |
| Tool calls neither repeat nor overreach | The same read is executed once per run; a write never comes from the cache and clears it; the consistency check runs the local deterministic layers only | [read dedup and local check ADR](docs/design/tool-read-deduplication-and-local-consistency.md) |
| Budgets are configuration | Steps, the total wait and the reservation lease are environment variables; the defaults are measured, not guessed | [platform contract](docs/api/platform-contract.md) |
| Behaviour is tested offline | Thirteen scripted scenarios assert which tool ran, whether a human was asked, and why the turn ended | [agent runtime evaluation](docs/reports/evaluation/agent-runtime-evaluation.md) |
| Prompts are decided by data | Twenty-four real calls compared the runtime prompt against none; the prompt stays off by default | [prompt experiment](docs/reports/evaluation/prompt-experiment.md) |
| Failures are named | The demo never passes an offline model off as a real one, and unexpected errors use one stable envelope | [live model observation](docs/reports/evaluation/live-model-smoke.zh.md) |
| Runs are observable | Every run keeps its events and a redacted trace; every tool attempt is audited with its risk level and outcome | [HTTP, SSE and trace contract](docs/api/platform-contract.md) |
| The architecture is code | Ten gates check dependency direction, framework ownership and "one implementation per meaning" on every build | [architecture gates and launcher](docs/design/architecture-gates-and-launcher.md) |

The [project highlights](docs/project/agent-project-highlights.zh.md) map every claim
above to the code and the command that verifies it. To read the whole project in one
pass, start from [the full picture of the project as it stands](docs/project/current-state.zh.md).

## The numbers as they stand

| Measure | Value | How to reproduce it |
| --- | --- | --- |
| Offline regression | 546 passed / 13 skipped | `python -m pytest -m "not model and not network" -q` |
| Architecture gates | 10 | `python -m pytest tests/architecture -q` |
| Agent behaviour evaluation | 13 scenarios, 100% pass | `python -m tests.evaluation.agent_behaviour_runner` |
| Real model observation | 3 models, 4/4 on GLM-5.3 | `python -m tests.evaluation.agent_live_canary` |
| Prompt comparison experiment | 24 real calls, both variants behave the same | `python -m tests.evaluation.agent_prompt_experiment` |
| End-to-end demo | one command, offline and deterministic | `python scripts/demo/run_agent_demo.py` |
| CI jobs | 7 (with real PostgreSQL / Qdrant) | `.github/workflows/ci.yml` |
| Version | `v0.1.0` | `git tag` |

The 13 skips are the cases that need a real PostgreSQL, a real Qdrant or
the optional fastcoref; the matching CI jobs cover them.  The behaviour
evaluation measures the **runtime**, not the writing: a scripted model
does not write stories.

## Run one complete agent session

The demo walks through the whole chain -- session, tool call, confirmation,
world write, idempotent replay and trace -- in one command, offline and
deterministically:

```bash
python -m pip install -r requirements-api.txt
python scripts/demo/run_agent_demo.py
```

With a model configured, `--mode live` sends one real turn instead:

```bash
python scripts/demo/run_agent_demo.py --mode live --message "I enter the ruined hall"
```

### Talk to a real OpenAI-compatible service

The platform reads three environment variables. Setting `OPENAI_BASE_URL` makes it ask that address, and it asks for the model named by `OPENAI_MODEL`:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:3425/v1
export OPENAI_API_KEY=<your key>
export OPENAI_MODEL=auto/glm-5.3-flash
```

Those three variables may also live in the `.env` file at the repository root:
the API service, the demo script and the live observation all read it, and an
exported variable wins over the file (an export is a deliberate override).
A container or an orchestrated deployment still injects the variables itself.

The live mode **never falls back to the offline demo model**: if the provider cannot be built, it reports the failure instead of pretending the run succeeded.

The run budget is configurable too. The defaults are the ones the platform has always used, so an environment that names nothing behaves exactly as before:

| Variable | Default | Meaning |
| --- | --- | --- |
| `AGENT_MAX_STEPS` | `4` | How many model calls one turn may make |
| `AGENT_TOTAL_TIMEOUT_SECONDS` | `180` | The model-and-tool budget of one turn, in seconds |
| `TURN_RESERVATION_LEASE_SECONDS` | `240` | The idempotency reservation lease, in seconds |
| `AGENT_MAX_READ_TOOL_CALLS` | the same as `AGENT_MAX_STEPS` | How many read tool calls one turn may make |
| `AGENT_MAX_WRITE_PROPOSALS` | `1` | How many write proposals one turn may produce; `0` makes the agent a reader |

The total budget has to stay shorter than the lease. The app refuses to start otherwise, because a lease that expires mid-run would break the guarantee that one idempotency key costs one model call. The full contract is in the [platform contract](docs/api/platform-contract.md).

To watch the runtime behave under a real model, run the canary:

```bash
python -m tests.evaluation.agent_live_canary
```

It is **not a gate** and it is not part of CI: a hosted runner cannot reach a service on the developer's own machine, and every run costs something. The most recent observation is recorded in the [live model smoke report](docs/reports/evaluation/live-model-smoke.zh.md).

## Play in Streamlit

Choose a genre, start a new game, then select a branch or type your own action. The game engine interprets actions, generates the next scene and updates a NetworkX knowledge graph of the story world. The sidebar lets you inspect the graph and load local saves. The game also includes an evaluation dashboard with automatic metrics and optional model-based evaluation.

From the repository root, copy [the environment template](config/.env.example) to `.env` and fill in the cloud model credentials. The template uses Xiaomi MiMo. To use a different OpenAI-compatible provider, set `MIMO_API_KEY`, `MIMO_BASE_URL` and `MIMO_MODEL` to that provider's values. The current game workflow uses the cloud client for generation. `NLG_MODE` does not switch that workflow. See the [model configuration contract](docs/design/model-and-configuration-contract.md) for variable precedence.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). Streamlit stores game saves in `saves/` by default. The launcher scripts and platform-specific notes are in the [Windows guide](docs/guides/deployment-windows.md) and [macOS guide](docs/guides/deployment-macos.md).

## Try the FastAPI demo

Use a Python environment with the lightweight dependencies. Python 3.11 is the CI baseline. For an offline demo, set `OPENAI_API_KEY` to an empty value (`export OPENAI_API_KEY=`) and leave `DATABASE_URL` and `QDRANT_URL` unset in the shell that starts the API. An empty process variable wins over the file, so a repository that carries an `.env` still runs the demo offline.

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn apps.api.main:app --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs), create a session with `POST /api/v1/sessions` and body `{"genre":"fantasy"}`, then submit `{"message":"Explore the ruins"}` to `POST /api/v1/sessions/{session_id}/turns`. Use the returned `run_id` to read its trace or events. The demo model echoes the action, and the in-memory session data is cleared when the API process stops.

| Configure | Behavior |
| --- | --- |
| `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` and `OPENAI_MODEL` | Enable the OpenAI-compatible model. The default model name is `gpt-4o-mini`. |
| `DATABASE_URL` | Store sessions, turns, world snapshots, confirmations and document versions in SQLite or PostgreSQL. |
| `QDRANT_URL`, optional `QDRANT_COLLECTION` | Enable lore ingestion and search using Qdrant and the built-in deterministic hash embedding. The default collection is `storyweaver_lore`. |

FastAPI reads these values from the process environment and reads the root `.env` file once at startup (the process environment wins). Streamlit reads its settings from the environment and the root `.env` file.

### Store API data locally

For a fresh SQLite database, run the following from the repository root using the environment with `requirements-api.txt` installed. On macOS or Linux, use `export DATABASE_URL="sqlite:///./storyweaver.db"` for the first line. For PostgreSQL, use a `postgresql+psycopg://…` URL.

```powershell
$env:DATABASE_URL = "sqlite:///./storyweaver.db"
python -m alembic upgrade head
python -m uvicorn apps.api.main:app --port 8000
```

The migration chain currently ends at `0006_sqlite_session_keys`. For an existing database, see the [persistence schema contract](docs/design/persistence-schema-contract.md) before upgrading.

### Run the API with Docker Compose

```bash
docker compose up --build
```

Compose starts PostgreSQL, Qdrant, a one-time Alembic migration job and the API at `127.0.0.1:8000`. Named volumes retain database and vector index data. Compose passes through `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL` when supplied.

### API endpoints

| Use case | Endpoints |
| --- | --- |
| Health and configuration | `GET /health/live`, `GET /health/ready`. Readiness reports the selected backend and retrieval configuration. |
| Sessions and turns | `POST /api/v1/sessions`, `GET /api/v1/sessions/{session_id}`, `POST /api/v1/sessions/{session_id}/turns`. A turn claims its `Idempotency-Key` before the model runs: a duplicate request answers `202` with the run that holds the key instead of paying for a second model call, a finished turn replays its stored response, and the same key with a different content is refused with `409 idempotency_conflict`. |
| Run diagnostics | `GET /api/v1/runs/{run_id}/trace`, `GET /api/v1/runs/{run_id}/events`. The events endpoint returns recorded events as server-sent events (SSE). |
| World update approval | `POST /api/v1/confirmations/{confirmation_id}/approve` or `/reject`. |
| Lore documents and search | `POST /api/v1/worlds/{world_id}/documents`, `GET /api/v1/worlds/{world_id}/documents`, `GET /api/v1/worlds/{world_id}/lore/search?q=...`. Upload the raw `text/plain` or `text/markdown` body with `X-Document-Id` and `X-Filename`. Upload and search return `503 retrieval_unavailable` when retrieval is unconfigured. |

Use the session ID as the world ID when uploading lore for an API session. Read the [HTTP, SSE and trace contract](docs/api/platform-contract.md) for request and event details.

## How it works

- **Streamlit and the game engine** use `app.py`, `src/ui/`, `src/engine/`, `src/nlu/` and `src/nlg/` for the playable adventure.
- **FastAPI and application services** use `apps/api/` and `src/application/` for sessions, turns and approvals. The agent in `src/agent/` runs with step, tool-call and time limits. World writes require user confirmation and checks of the proposal hash and current world version.
- **World state and lore** serve different parts of the story. The knowledge graph tracks the current world state. Retrieval-augmented generation (RAG) looks up published reference material by world and returns source citations. `src/retrieval/` builds the search index, and the published document version controls what readers can see.
- **Structured knowledge-graph view**. The sidebar graph is a structured read of the world: entity types are encoded by colour and shape, node size and outline show importance, and relations are coloured by meaning with dashed lines for low confidence. Filter by type, scrub back through turns, search entities, and open a node to read its description, status and every relation it takes part in. The page is self-contained and works offline. See [Structured knowledge-graph visualisation](docs/design/kg-visualization.md).
- **API storage** lives in `src/persistence/` and `alembic/`. The run, turn messages, confirmation proposal and tool-attempt records are saved together in one transaction.

## Test and explore

Run the offline platform and architecture checks with `requirements-api.txt` installed:

```bash
python -m pytest tests/architecture -q
python -m pytest tests/agent tests/application tests/retrieval tests/api tests/persistence -q
```

For offline checks of the game as well, install Streamlit alongside the lightweight dependencies and run:

```bash
python -m pytest tests/engine tests/kg tests/test_start_game.py tests/test_state_manager.py tests/test_rerun.py -m "not model and not network" -q
```

CI also tests PostgreSQL and Qdrant against dedicated services. See the [CI workflow](.github/workflows/ci.yml) for the full commands and environment variables, and the [evaluation guide](tests/evaluation/README.md) for benchmarks.

The behaviour of the agent runtime is measured on its own, offline and
without a network:

```bash
python -m tests.evaluation.agent_behaviour_runner
```

The report lists thirteen scenarios -- tool choice, the write policy, the step
budget, the failure reasons, the cost of an idempotency key, the protocol
round trip of a tool result, the same read executed once, a spent tool quota
ending the turn with a reason of its own -- and states plainly what it does
not measure. See
[the agent runtime evaluation](docs/reports/evaluation/agent-runtime-evaluation.md).

- [Documentation index](docs/README.md)
- [One page project card: what it is, what to write, how to reproduce it](docs/project/agent-project-card.zh.md)
- [Interview notes: the motive, the alternatives and the limits of every decision](docs/project/interview-notes.zh.md)
- [Project highlights: every claim and how to verify it](docs/project/agent-project-highlights.zh.md)
- [Agent runtime evaluation](docs/reports/evaluation/agent-runtime-evaluation.md)
- [Live model smoke observation](docs/reports/evaluation/live-model-smoke.zh.md)
- [Agent platform architecture](docs/design/agent-platform-architecture.md)
- [Lore publication and retrieval contract](docs/design/lore-publication-contract.md)
- [Architecture governance and recorded decisions](docs/design/architecture-governance-plan.zh.md)

## License

[MIT](LICENSE) · Copyright (c) 2026 Ricky MA
