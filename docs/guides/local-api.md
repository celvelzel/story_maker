# Run the StoryWeaver API locally

[Back to the README](../../README.md) · [中文](local-api.zh.md)

Run commands from the repository root in a Python 3.11 virtual environment with the [API dependencies](../../requirements-api.txt) installed. Stop the server with Ctrl+C before reusing port 8000.

## Try the echo model

This command clears the model key and both storage URLs in the child process only. It uses in-memory sessions even with a root `.env` file.

```bash
python -c "import os, uvicorn; os.environ.update(OPENAI_API_KEY='', DATABASE_URL='', QDRANT_URL=''); uvicorn.run('apps.api.main:app', host='127.0.0.1', port=8000)"
```

Open [Swagger UI](http://127.0.0.1:8000/docs), create a session with `POST /api/v1/sessions` and body `{"genre":"fantasy"}`, then submit `{"message":"Explore the ruins"}` to `POST /api/v1/sessions/{session_id}/turns`. Use the returned `run_id` to read its trace or events. The demo model echoes the action, and the in-memory session data is cleared when the API process stops.

## Connect a model and storage

| Configure | Behavior |
| --- | --- |
| `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` and `OPENAI_MODEL` | Enable the OpenAI-compatible model. The default model name is `gpt-4o-mini`. |
| `DATABASE_URL` | Store sessions, turns, world snapshots, confirmations and document versions in SQLite or PostgreSQL. |
| `QDRANT_URL`, optional `QDRANT_COLLECTION` | Enable lore ingestion and search using Qdrant and the built-in deterministic hash embedding. The default collection is `storyweaver_lore`. |

FastAPI reads these values from the process environment and reads the root `.env` file once at startup (the process environment wins). Streamlit reads its settings from the environment and the root `.env` file.

### Send a live turn

Set the `OPENAI_*` values above and run the script without starting a server. It sends the message to your provider and may incur charges. It exits with an error if only the echo model is available.

```bash
python scripts/demo/run_agent_demo.py --mode live --message "I enter the ruined hall"
```

### Store API data locally

For a fresh SQLite database, run the following from the repository root using the environment with `requirements-api.txt` installed. On macOS or Linux, use `export DATABASE_URL="sqlite:///./storyweaver.db"` for the first line. For PostgreSQL, use a `postgresql+psycopg://…` URL.

```powershell
$env:DATABASE_URL = "sqlite:///./storyweaver.db"
python -m alembic upgrade head
python -m uvicorn apps.api.main:app --port 8000
```

For an existing database, see the [persistence schema contract](../design/persistence-schema-contract.md) before upgrading.

### Run the API with Docker Compose

```bash
docker compose up --build
```

Compose starts PostgreSQL, Qdrant, a one-time Alembic migration job and the API at `127.0.0.1:8000`. Named volumes retain database and vector index data. Compose passes through `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL` when supplied.

## Search lore and diagnose failures

Use the session ID as the world ID. With Qdrant configured, upload plain text or Markdown and search published lore within that world. Upload and search return `503 retrieval_unavailable` without retrieval. The `/health/ready` endpoint reports configuration only. It does not probe backend connectivity.

[Headers, events and budgets](../api/platform-contract.md) · [Retries and unknown outcomes](../design/turn-idempotency-contract.md) · [Lore publication](../design/lore-publication-contract.md)
