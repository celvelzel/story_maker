# StoryWeaver: bounded Agent runtime for interactive fiction

> Last updated: 2026-09-19

**[English](README.md) | [中文](README_zh.md)**

StoryWeaver is an interactive text-adventure engine that keeps the existing Streamlit NLU/NLG/NetworkX experience and adds a bounded, observable single-Agent platform. The product is intentionally single-Agent; “multi-agent” in the development plan describes task coordination, not the runtime architecture.

## Current upgrade scope

- Finite Agent loop with a four-step default model budget, an actual tool-call budget, total/model/tool timeouts, sequential execution, safe errors, explicit termination reasons, and structured run events.
- Injectable OpenAI-compatible model adapter and deterministic `FakeAgentModel` for offline tests.
- Tool Registry with stable JSON Schema, Pydantic validation, fixed permissions, retry policy, timeouts, read/write separation, and confirmation-gated world writes.
- Transactional `WorldStateGateway` for the legacy NetworkX graph: bounded reads, expected-version checks, copy-then-commit writes, and rollback on failed batches.
- Repository/UoW ports with in-memory and SQLAlchemy adapters for sessions, messages, runs, tool calls, world snapshots, confirmations, and document versions. Turn idempotency and confirmation state survive process restarts.
- RAG ingestion with deterministic parsing/chunking, version states (`pending → indexing → active/failed/superseded`), checksum/config idempotency, world/active filtering, provenance citations, prompt-injection blocking, and optional deterministic reranking.
- FastAPI endpoints for sessions, turns, traces, SSE events, confirmations, health/readiness, lore document ingestion/listing, and world-scoped lore search.
- Alembic migrations through `0003_document_media_type`, a lightweight API image, PostgreSQL/Qdrant Compose services, and model-free CI checks.

The legacy `GameEngine.process_turn()` and Streamlit path remain available. Large local models, OCR/web crawling, Redis, Multi-Agent business orchestration, production SLA claims, and unmeasured résumé metrics remain outside this upgrade.

## Quick start

### Existing Streamlit experience

```bash
python -m venv .venv
# Windows
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
# macOS/Linux: use scripts/start/start_project_prod.sh
```

### Lightweight API in offline mode

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn apps.api.main:app --reload --port 8000
```

Without `DATABASE_URL`, the factory uses an in-memory repository and the safe local demo model. Inject `OpenAICompatibleModel`, a SQLAlchemy UoW, and a retriever when embedding the API in another service.

Useful endpoints:

- `GET /health/live` and `GET /health/ready`
- `POST /api/v1/sessions`
- `POST /api/v1/sessions/{session_id}/turns` with optional `Idempotency-Key`
- `GET /api/v1/runs/{run_id}/events` and `/trace`
- `POST /api/v1/confirmations/{confirmation_id}/approve` or `/reject`
- `POST /api/v1/worlds/{world_id}/documents` using `X-Document-Id` and `X-Filename` headers
- `GET /api/v1/worlds/{world_id}/documents` and `/lore/search?q=...`

### Durable API mode

Set `DATABASE_URL` to a PostgreSQL or SQLite URL, run the migration, then start Uvicorn:

```bash
$env:DATABASE_URL = "sqlite:///./storyweaver.db"  # PowerShell example
alembic upgrade head
python -m uvicorn apps.api.main:app --port 8000
```

The API keeps external model/vector calls outside database transactions. World writes validate the proposal hash and expected world version before one-time confirmation approval.

### Docker Compose

```bash
docker compose up --build
```

Compose starts PostgreSQL, Qdrant, an Alembic migration job, and the API. Named volumes retain database and vector data. The API is bound to `127.0.0.1:8000`; provider credentials are supplied through the environment and are not committed.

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

The KG answers “what is true in the current story”; RAG answers “what does the static setting reference say”. RAG results cannot directly mutate the KG. A write must pass allowlists, proposal hashing, expected-version validation, and user confirmation.

## Testing and migrations

```bash
# Offline platform gate
python -m pytest tests/agent tests/retrieval tests/api tests/persistence -q

# Full repository regression
python -m pytest -q

# Database migration smoke test
alembic upgrade head
```

Core platform tests use fake model/embedding/repository components and do not call the network or download models. The full suite also covers the retained NLU/NLG/knowledge-graph path; its generated evaluation timestamps are not release evidence.

## Project structure

```text
story_maker/
├── apps/api/                  # FastAPI routes and public schemas
├── src/agent/                 # contracts, model adapter, registry, runtime, tools
├── src/engine/                # legacy engine and WorldStateGateway
├── src/persistence/           # ports, SQLAlchemy models, repositories, DB factory
├── src/retrieval/             # parser, chunker, embeddings, ingestion, retrieval, safety
├── alembic/                   # migration environment and revisions
├── tests/agent/               # offline Agent contract/runtime scenarios
├── tests/retrieval/           # deterministic RAG, ingestion, reranking and safety tests
├── tests/api/                 # FastAPI/SSE/confirmation/RAG tests
├── tests/persistence/         # in-memory and SQLite repository tests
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

The implementation does not claim production-grade throughput or quality numbers without a reproducible report. Any future Agent/RAG evaluation must preserve raw per-case results, model versions, configuration fingerprints, commit IDs, and latency definitions.
