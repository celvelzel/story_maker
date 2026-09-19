# StoryWeaver: bounded Agent runtime for interactive fiction

> Last updated: 2026-09-19

**[English](README.md) | [中文](README_zh.md)**

StoryWeaver is an interactive text-adventure engine that combines the existing NLU/NLG/NetworkX story engine with a finite, observable single-Agent runtime. The upgrade preserves the Streamlit path and adds explicit tool contracts, confirmation-gated world writes, static-lore RAG, FastAPI/SSE boundaries, SQLAlchemy/Alembic persistence models, and a Docker Compose deployment foundation.

## What is implemented

- Finite Agent loop with a four-step default budget, total timeout, sequential tool calls, safe error objects, and explicit termination reasons.
- Injectable OpenAI-compatible model adapter plus deterministic `FakeAgentModel` for offline tests.
- Tool Registry with JSON Schema export, Pydantic validation, fixed risk/retry/timeout policy, and read/write separation.
- `query_world_state` and `check_story_consistency` read tools; `update_world_state` creates a canonical proposal and never writes before confirmation.
- NetworkX `WorldStateGateway` with bounded reads, expected-version checks, copy-then-commit writes, and rollback on failed batches.
- Deterministic lore parsing/chunking, configuration fingerprints, hash embeddings, world/active filtering, structured insufficient evidence, citation provenance, injection flags, and an optional Qdrant adapter.
- FastAPI endpoints for sessions, turns, traces, SSE run events, health/readiness, and one-time confirmation approval/rejection.
- SQLAlchemy 2 models and an Alembic baseline for sessions, messages, runs, tool calls, world state, confirmations, and document versions.
- Lightweight API requirements, Dockerfile, PostgreSQL/Qdrant/migration/API Compose services, and CI checks that do not download models.

## Architecture boundary

```text
FastAPI / SSE
      |
Agent Runtime ---- Tool Registry ---- WorldStateGateway ---- legacy KnowledgeGraph
      |                    |
  Model adapter       RAG tools ---- Retriever ---- InMemory or Qdrant
      |
Persistence ports ---- SQLAlchemy models / Alembic
```

The KG answers “what is true in the current story”; RAG answers “what does the static setting reference say”. RAG results cannot directly mutate the KG. A write must go through `update_world_state`, pass allowlists, be confirmed, and commit against the expected world version.

## Quick start

### Existing Streamlit experience

```bash
python -m venv .venv
# Windows
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
# macOS/Linux: use scripts/start/start_project_prod.sh
```

The legacy path remains available for NLU/NLG experiments and the original story UI.

### Lightweight API locally

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn apps.api.main:app --reload --port 8000
```

The default app factory is an offline in-memory demo so it is safe to run without a paid model, PostgreSQL, or Qdrant. Replace the injected model/repository/vector adapters for a durable deployment.

Useful endpoints:

- `GET /health/live` and `GET /health/ready`
- `POST /api/v1/sessions`
- `POST /api/v1/sessions/{session_id}/turns` with optional `Idempotency-Key`
- `GET /api/v1/runs/{run_id}/events` and `/trace`
- `POST /api/v1/confirmations/{confirmation_id}/approve` or `/reject`

### Docker Compose foundation

```bash
docker compose up --build
```

This starts PostgreSQL, Qdrant, an Alembic migration job, and the API. Database and Qdrant data use named volumes; the API is bound to `127.0.0.1:8000` by default. Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` only when switching from the offline model to a compatible provider. Do not commit `.env` or secrets.

## Testing

The default pytest collection excludes only the legacy direct fastcoref smoke test when the optional package is not installed. Core Agent, RAG, API, and persistence tests use fakes and do not access the network.

```bash
python -m pytest -q
# lightweight platform gate
python -m pytest tests/agent tests/retrieval tests/api -q
# migration smoke test
alembic upgrade head
```

Verified on 2026-09-19: `311 passed` for the repository test suite. This is a local regression result, not a production performance or high-concurrency claim.

## Project structure

```text
story_maker/
├── apps/api/                  # FastAPI routes and public schemas
├── src/agent/                 # contracts, model adapter, registry, runtime, tools
├── src/engine/                # legacy engine plus WorldStateGateway
├── src/persistence/           # ports, SQLAlchemy models, DB factory
├── src/retrieval/             # parser, chunker, embeddings, retrievers, safety
├── alembic/                   # migration environment and initial revision
├── tests/agent/               # offline Agent contract/runtime scenarios
├── tests/retrieval/           # deterministic RAG and safety tests
├── tests/api/                 # FastAPI/SSE/confirmation tests
├── Dockerfile
├── docker-compose.yml
├── requirements-api.txt       # lightweight API/runtime dependencies
└── requirements.txt           # existing NLU/Streamlit/ML environment
```

## Upgrade design documents

- [Agent platform architecture](docs/design/agent-platform-architecture.md)
- [RAG architecture and payload contract](docs/design/rag-architecture.md)
- [HTTP/SSE/trace contract](docs/api/platform-contract.md)
- [Upgrade baseline](docs/reports/storyweaver-upgrade-baseline-2026-09-19.md)

The implementation intentionally does not claim Multi-Agent orchestration, downloaded large models in Docker, OCR/web ingestion, production SLA, or unmeasured résumé metrics.
