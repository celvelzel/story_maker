"""FastAPI boundary around the finite Agent runtime.

The default app is an offline in-memory demo. Supplying ``DATABASE_URL``
switches the same routes to SQLAlchemy repositories; the Agent and API code
does not change with the storage backend.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from src.agent.contracts import ModelResponse, RunState, TerminationReason, utc_now
from src.agent.model import AgentModel, OpenAICompatibleModel
from src.agent.runtime import AgentRuntime
from src.agent.tools.base import ToolContext
from src.agent.tools.lore_tools import lore_tool
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway
from src.knowledge_graph.graph import KnowledgeGraph
from src.persistence.db import create_database_engine
from src.persistence.models import Base
from src.persistence.ports import ConfirmationRecord, MessageRecord, SessionRecord, WorldStateRecord
from src.persistence.repositories import InMemoryUnitOfWork, SqlAlchemyUnitOfWork, _MemoryState
from src.retrieval.ingestion import LoreIngestionService
from src.retrieval.embeddings import HashEmbedding
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.retriever import LoreRetriever

from .schemas import ConfirmationResponse, CreateSessionRequest, ErrorBody, SessionResponse, TurnRequest, TurnResponse


class LocalDemoModel:
    """Safe offline default; replace with OpenAICompatibleModel in deployment."""

    def complete(self, messages, tools=()):
        latest = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
        return ModelResponse(content=f"StoryWeaver received: {latest}", finish_reason="stop")


def _world_from_record(record: WorldStateRecord) -> WorldStateGateway:
    return WorldStateGateway(KnowledgeGraph.from_dict(record.snapshot), version=record.version)


def _world_record(session_id: str, world: WorldStateGateway) -> WorldStateRecord:
    return WorldStateRecord(session_id=session_id, version=world.version, snapshot=world.kg.to_dict(), updated_at=utc_now())


def _proposal_hash(arguments: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _build_default_model() -> AgentModel:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return LocalDemoModel()
    try:
        from openai import OpenAI
        client_kwargs = {"api_key": api_key}
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        if base_url:
            client_kwargs["base_url"] = base_url
        return OpenAICompatibleModel(OpenAI(**client_kwargs), model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    except Exception:
        # Missing optional SDK/configuration must not make the offline API
        # unusable; the readiness endpoint still exposes the storage state.
        return LocalDemoModel()


def _build_default_retriever() -> LoreRetriever | None:
    qdrant_url = os.getenv("QDRANT_URL", "").strip()
    if not qdrant_url:
        return None
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        dimension = 32
        collection = os.getenv("QDRANT_COLLECTION", "storyweaver_lore")
        client = QdrantClient(url=qdrant_url, timeout=5)
        try:
            client.get_collection(collection)
        except Exception:
            client.create_collection(collection_name=collection, vectors_config=VectorParams(size=dimension, distance=Distance.COSINE))
        return LoreRetriever(QdrantVectorStore(client, collection), HashEmbedding(dimension))
    except Exception:
        return None


def create_app(
    *,
    model: AgentModel | None = None,
    database_url: str | None = None,
    create_schema: bool = False,
    retriever: Any | None = None,
) -> FastAPI:
    app = FastAPI(title="StoryWeaver API", version="1.1.0")
    model = model or _build_default_model()
    retriever = retriever or _build_default_retriever()
    database_url = database_url or os.getenv("DATABASE_URL") or ""
    if database_url:
        engine = create_database_engine(database_url)
        if create_schema:
            Base.metadata.create_all(engine)
        app.state.uow_factory = lambda: SqlAlchemyUnitOfWork(engine)
        app.state.storage_backend = "sqlalchemy"
    else:
        memory_state = _MemoryState()
        app.state.uow_factory = lambda: InMemoryUnitOfWork(memory_state)
        app.state.storage_backend = "in_memory_demo"

    def error(code: str, message: str, trace_id: str, status: int = 400, details=None):
        raise HTTPException(status_code=status, detail=ErrorBody(code=code, message=message, trace_id=trace_id, details=details or []).model_dump(mode="json"))

    def runtime_factory() -> AgentRuntime:
        definitions = default_world_tools()
        if retriever is not None:
            definitions.append(lore_tool())
        return AgentRuntime(model, ToolRegistry(definitions))

    app.state.runtime_factory = runtime_factory
    app.state.ingestion = LoreIngestionService(retriever, app.state.uow_factory) if retriever is not None else None

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        if isinstance(exc.detail, dict) and {"code", "message", "trace_id"}.issubset(exc.detail):
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        body = ErrorBody(code="http_error", message=str(exc.detail), trace_id=trace_id)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        details = [{"field": ".".join(str(part) for part in item.get("loc", [])), "reason": item.get("msg", "invalid value")} for item in exc.errors()]
        body = ErrorBody(code="validation_error", message="Request validation failed", trace_id=trace_id, details=details)
        return JSONResponse(status_code=422, content=body.model_dump(mode="json"))

    @app.get("/health/live")
    async def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready():
        return {"status": "ready", "database": app.state.storage_backend, "vector_store": "configured" if retriever else "in_memory_demo"}

    @app.post("/api/v1/worlds/{world_id}/documents", status_code=201)
    async def upload_lore_document(world_id: str, request: Request):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        if app.state.ingestion is None:
            error("retrieval_unavailable", "Lore ingestion is not configured", trace_id, 503)
        document_id = request.headers.get("X-Document-Id")
        filename = request.headers.get("X-Filename")
        media_type = request.headers.get("Content-Type", "text/plain").split(";", 1)[0].strip()
        if not document_id or not filename:
            error("invalid_document_metadata", "X-Document-Id and X-Filename are required", trace_id, 422)
        if media_type not in {"text/plain", "text/markdown"}:
            error("unsupported_media_type", "Only text/plain and text/markdown are supported by the lightweight parser", trace_id, 415)
        outcome = app.state.ingestion.ingest(world_id=world_id, document_id=document_id, filename=filename, content=await request.body(), media_type=media_type)
        if outcome.status.value == "failed":
            error("document_index_failed", outcome.error or "Document indexing failed", trace_id, 422)
        return {"version_id": outcome.version_id, "status": outcome.status.value, "chunk_count": outcome.chunk_count, "already_indexed": outcome.already_indexed}

    @app.get("/api/v1/worlds/{world_id}/documents")
    async def list_lore_documents(world_id: str):
        with app.state.uow_factory() as uow:
            return {"documents": [record.model_dump(mode="json") for record in uow.documents.list(world_id)]}

    @app.get("/api/v1/worlds/{world_id}/lore/search")
    async def search_lore(world_id: str, request: Request):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        if retriever is None:
            error("retrieval_unavailable", "Lore retrieval is not configured", trace_id, 503)
        query = request.query_params.get("q", "")
        try:
            top_k = int(request.query_params.get("top_k", "5"))
            context = retriever.search(query, world_id=world_id, top_k=top_k)
        except (TypeError, ValueError) as exc:
            error("invalid_retrieval_query", str(exc), trace_id, 422)
        return context.model_dump(mode="json")

    @app.post("/api/v1/sessions", response_model=SessionResponse, status_code=201)
    async def create_session(payload: CreateSessionRequest):
        now = utc_now()
        session_id = str(uuid4())
        session = SessionRecord(session_id=session_id, user_id=payload.user_id, genre=payload.genre, created_at=now, updated_at=now)
        world = WorldStateGateway()
        with app.state.uow_factory() as uow:
            uow.sessions.create(session)
            uow.worlds.save(_world_record(session_id, world), expected_version=0)
            uow.commit()
        return SessionResponse(session_id=session_id, genre=payload.genre, world_version=world.version, created_at=now)

    @app.get("/api/v1/sessions/{session_id}", response_model=SessionResponse)
    async def get_session(session_id: str, request: Request):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        with app.state.uow_factory() as uow:
            session = uow.sessions.get(session_id)
            world = uow.worlds.get(session_id)
        if not session or not world:
            error("not_found", "Session not found", trace_id, 404)
        return SessionResponse(session_id=session_id, genre=session.genre, world_version=world.version, created_at=session.created_at)

    @app.post("/api/v1/sessions/{session_id}/turns", response_model=TurnResponse)
    async def submit_turn(session_id: str, payload: TurnRequest, request: Request, idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        with app.state.uow_factory() as uow:
            session = uow.sessions.get(session_id)
            world_record = uow.worlds.get(session_id)
            existing = uow.runs.find_by_idempotency(session_id, idempotency_key) if idempotency_key else None
            recent = uow.messages.recent(session_id, 6) if session else []
        if not session or not world_record:
            error("not_found", "Session not found", trace_id, 404)
        if existing and existing.response_payload:
            return TurnResponse.model_validate(existing.response_payload)

        run_id = str(uuid4())
        world = _world_from_record(world_record)
        context_metadata = {"world_id": session_id, "retriever": retriever} if retriever is not None else {"world_id": session_id}
        result = app.state.runtime_factory().run(
            session_id=session_id,
            user_input=payload.message,
            tool_context=ToolContext(session_id, run_id, world, trace_id, context_metadata),
            recent_messages=[{"role": item.role, "content": item.content} for item in recent],
        )
        response = TurnResponse(
            run_id=result.run.run_id,
            trace_id=result.run.trace_id,
            state=result.run.state.value,
            termination_reason=result.run.termination_reason.value if result.run.termination_reason else None,
            text=result.text,
            confirmation=result.confirmation,
            tool_results=[item.model_dump(mode="json") for item in result.tool_results],
        )
        result.run.idempotency_key = idempotency_key
        result.run.response_payload = {**response.model_dump(mode="json"), "events": result.events}
        with app.state.uow_factory() as uow:
            uow.runs.create(result.run)
            now = utc_now()
            uow.messages.append(MessageRecord(message_id=str(uuid4()), session_id=session_id, role="user", content=payload.message, run_id=result.run.run_id, created_at=now))
            if result.text:
                uow.messages.append(MessageRecord(message_id=str(uuid4()), session_id=session_id, role="assistant", content=result.text, run_id=result.run.run_id, created_at=utc_now()))
            if result.confirmation:
                uow.confirmations.create(ConfirmationRecord(proposal=result.confirmation, created_at=now))
            uow.commit()
        return response

    @app.get("/api/v1/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        with app.state.uow_factory() as uow:
            run = uow.runs.get(run_id)
        if not run:
            error("not_found", "Run not found", trace_id, 404)
        events = run.response_payload.get("events") or [{"event": "run_started", "run_id": run_id, "trace_id": run.trace_id}]

        async def stream():
            for item in events:
                name = item.get("event", "stage")
                yield f"event: {name}\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/v1/runs/{run_id}/trace")
    async def get_trace(run_id: str, request: Request):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        with app.state.uow_factory() as uow:
            run = uow.runs.get(run_id)
        if not run:
            error("not_found", "Run not found", trace_id, 404)
        return {"run_id": run_id, "trace_id": run.trace_id, "state": run.state.value, "step_count": run.step_count, "termination_reason": run.termination_reason.value if run.termination_reason else None, "events": run.response_payload.get("events", [])}

    async def act_on_confirmation(confirmation_id: str, approve: bool, request: Request):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        with app.state.uow_factory() as uow:
            item = uow.confirmations.get(confirmation_id)
            if not item:
                error("not_found", "Confirmation not found", trace_id, 404)
            if item.acted_at is not None or item.proposal.status != "pending":
                error("confirmation_already_acted", "Confirmation can only be acted once", trace_id, 409)
            now = utc_now()
            if now >= item.proposal.expires_at:
                uow.confirmations.act_once(confirmation_id, status="expired", acted_at=now)
                run = uow.runs.get(item.proposal.run_id)
                if run:
                    run.state = RunState.FAILED
                    run.termination_reason = TerminationReason.CONFIRMATION_EXPIRED
                    uow.runs.update(run)
                uow.commit()
                return ConfirmationResponse(confirmation_id=confirmation_id, status="expired")
            if not approve:
                uow.confirmations.act_once(confirmation_id, status="rejected", acted_at=now)
                run = uow.runs.get(item.proposal.run_id)
                if run:
                    run.state = RunState.FAILED
                    run.termination_reason = TerminationReason.CONFIRMATION_REJECTED
                    uow.runs.update(run)
                uow.commit()
                return ConfirmationResponse(confirmation_id=confirmation_id, status="rejected")

            proposal = item.proposal
            if _proposal_hash(proposal.canonical_arguments) != proposal.proposal_hash:
                error("confirmation_tampered", "Confirmation proposal hash does not match", trace_id, 409)
            world_record = uow.worlds.get(proposal.session_id)
            if world_record is None:
                error("not_found", "Session world state not found", trace_id, 404)
            world = _world_from_record(world_record)
            arguments = dict(proposal.canonical_arguments)
            expected_version = proposal.expected_world_version
            arguments.pop("expected_world_version", None)
            arguments.pop("idempotency_key", None)
            try:
                world.apply_operations([arguments], expected_version=expected_version)
                uow.worlds.save(_world_record(proposal.session_id, world), expected_version=expected_version)
            except ValueError as exc:
                error("world_version_conflict", str(exc), trace_id, 409)
            uow.confirmations.act_once(confirmation_id, status="approved", acted_at=now)
            run = uow.runs.get(proposal.run_id)
            if run:
                run.state = RunState.COMPLETED
                uow.runs.update(run)
            session = uow.sessions.get(proposal.session_id)
            if session:
                uow.sessions.save(session.model_copy(update={"world_version": world.version, "updated_at": now}))
            uow.commit()
            return ConfirmationResponse(confirmation_id=confirmation_id, status="approved", world_version=world.version)

    @app.post("/api/v1/confirmations/{confirmation_id}/approve", response_model=ConfirmationResponse)
    async def approve(confirmation_id: str, request: Request):
        return await act_on_confirmation(confirmation_id, True, request)

    @app.post("/api/v1/confirmations/{confirmation_id}/reject", response_model=ConfirmationResponse)
    async def reject(confirmation_id: str, request: Request):
        return await act_on_confirmation(confirmation_id, False, request)

    return app


app = create_app()
