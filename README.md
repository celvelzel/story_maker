# StoryWeaver

**[English](README.md) | [中文](README_zh.md)**

StoryWeaver is an interactive text adventure for local, single-player use. Open **Streamlit** to play a story, or use **FastAPI** to exercise the separate single-agent runtime and inspect its decisions.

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

Use a Python environment with the lightweight dependencies. Python 3.11 is the CI baseline. For an offline demo, leave `OPENAI_API_KEY`, `DATABASE_URL` and `QDRANT_URL` unset in the shell that starts the API.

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

FastAPI reads these values from the process environment. Streamlit reads its settings from the environment and the root `.env` file.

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

- [Documentation index](docs/README.md)
- [Agent platform architecture](docs/design/agent-platform-architecture.md)
- [Lore publication and retrieval contract](docs/design/lore-publication-contract.md)
- [Architecture governance and recorded decisions](docs/design/architecture-governance-plan.zh.md)
