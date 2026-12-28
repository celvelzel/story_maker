"""FastAPI boundary around the finite Agent runtime.

The default app is an offline in-memory demo. Supplying ``DATABASE_URL``
switches the same routes to SQLAlchemy repositories; the Agent and API code
does not change with the storage backend.

Routes parse requests and map results and errors to HTTP.  The business
rules and the transaction boundaries live in ``src.application``.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from src.agent.contracts import ModelResponse
from src.agent.model import AgentModel, OpenAICompatibleModel
from src.agent.prompt import RUNTIME_PROMPT_VERSION, build_runtime_prompt
from src.agent.runtime import AgentRuntime
from src.agent.tools.lore_tools import lore_tool
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.application import ApplicationError, ConfirmationService, SessionService, TurnInProgress
from src.persistence.db import create_database_engine
from src.persistence.models import Base
from src.persistence.repositories import SqlAlchemyUnitOfWork, create_in_memory_uow_factory
from src.retrieval.bootstrap import build_retriever_from_env
from src.retrieval.ingestion import LoreIngestionService
from src.retrieval.publication import LoreSearchService, PublishedVersions
from src.retrieval.retriever import LoreRetriever
from src.utils.env_file import load_env_file, project_env_file
from src.utils.failures import safe_reason

from .schemas import (
    ConfirmationResponse,
    CreateSessionRequest,
    ErrorBody,
    SessionResponse,
    TurnAcceptedResponse,
    TurnRequest,
    TurnResponse,
)

logger = logging.getLogger(__name__)

#: The model the API asks for when the environment does not name one.
DEFAULT_API_MODEL = "gpt-4o-mini"

#: The run budget the environment may raise.  The defaults are the ones
#: the runtime has always used, so an environment that names nothing
#: behaves exactly as before.
DEFAULT_AGENT_MAX_STEPS = 4
#: The budget a turn gets when the environment names none.  It has to
#: fit inside the reservation lease, and it has to be long enough for a
#: real model: one measured turn on a reasoning model took 97 seconds
#: over three model calls, and a 30 second budget ended those turns
#: with `total_timeout` before the model could answer.
DEFAULT_AGENT_TOTAL_TIMEOUT_SECONDS = 180.0
MAX_AGENT_MAX_STEPS = 32
MAX_AGENT_TOTAL_TIMEOUT_SECONDS = 600.0
#: The tool budget is allocated per risk level.  The defaults are the
#: behaviour that always was: a read answers a question, a write
#: proposes one change to the world, and a turn proposes one change.
#: The read budget follows the step budget unless the environment
#: names one of its own.
DEFAULT_AGENT_MAX_WRITE_PROPOSALS = 1
MAX_AGENT_TOOL_BUDGET = 64

#: The time the request still needs after the model budget is spent:
#: writing the run, the messages and the proposal.
TURN_SUBMISSION_MARGIN_SECONDS = 15.0


#: Stable error code to HTTP status. The codes are owned by the application
#: layer and by the routes below; the status is a transport decision.
ERROR_STATUS = {
    "not_found": 404,
    "confirmation_already_acted": 409,
    "confirmation_tampered": 409,
    "world_version_conflict": 409,
    "idempotency_conflict": 409,
    "turn_outcome_unknown": 409,
    "retrieval_unavailable": 503,
    "invalid_document_metadata": 422,
    "unsupported_media_type": 415,
    "document_index_failed": 422,
    "invalid_retrieval_query": 422,
    "retrieval_failed": 503,
}

#: Default for the reservation lease.  The environment may raise it.
#: It has to stay longer than the run budget plus the submission
#: margin, so it moves with the budget.
DEFAULT_TURN_RESERVATION_LEASE_SECONDS = 240.0


class LocalDemoModel:
    """Safe offline default; replace with OpenAICompatibleModel in deployment."""

    def complete(self, messages, tools=()):
        latest = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
        return ModelResponse(content=f"StoryWeaver received: {latest}", finish_reason="stop")


def model_is_live(model: AgentModel) -> bool:
    """Return whether the model talks to a provider.

    The API falls back to the offline demo model when the environment
    names no provider.  A caller that claims to have run against a real
    model has to be able to tell the two apart, so the check lives here
    rather than in every caller.
    """
    return not isinstance(model, LocalDemoModel)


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
        # An empty model name would ask the provider for nothing.
        model = os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_API_MODEL
        return OpenAICompatibleModel(OpenAI(**client_kwargs), model=model)
    except Exception:
        # Missing optional SDK/configuration must not make the offline API
        # unusable; the readiness endpoint still exposes the storage state.
        return LocalDemoModel()


def _build_default_retriever() -> LoreRetriever | None:
    # The retrieval package owns the vector store and builds it; this
    # boundary only asks for the one the environment describes.
    return build_retriever_from_env()


def _trace_id(request: Request) -> str:
    """Return the correlation id of a request."""
    return request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")


def read_positive_int(name: str, *, default: int, upper: int) -> int:
    """Return a positive integer from the environment.

    An invalid value is refused instead of being replaced by the
    default: a typo in a budget would otherwise silently change how long
    a turn may run.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1 or value > upper:
        raise ValueError(f"{name} must be between 1 and {upper}, got {value}")
    return value


def read_positive_float(name: str, *, default: float, upper: float) -> float:
    """Return a positive number from the environment."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0 or value > upper:
        raise ValueError(f"{name} must be between 0 (exclusive) and {upper}, got {value}")
    return value


def read_non_negative_int(name: str, *, default: int, upper: int) -> int:
    """Return a non-negative integer from the environment.

    Zero is allowed here because a budget of zero is a decision, not a
    mistake: a deployment may run an Agent that may not write the world.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 0 or value > upper:
        raise ValueError(f"{name} must be between 0 and {upper}, got {value}")
    return value


def read_lease_seconds() -> float:
    """Return the reservation lease the environment asks for."""
    raw = os.getenv("TURN_RESERVATION_LEASE_SECONDS", "").strip()
    if not raw:
        return DEFAULT_TURN_RESERVATION_LEASE_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"TURN_RESERVATION_LEASE_SECONDS must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"TURN_RESERVATION_LEASE_SECONDS must be positive, got {value}")
    return value


def read_runtime_prompt_enabled() -> bool:
    """Return whether the runtime prompt contract is given to the model.

    The prompt is off by default.  A comparison on a real model showed
    it changes no behaviour on the model that was measured, so it stays
    an explicit choice rather than something every run pays for.
    """
    return os.getenv("AGENT_RUNTIME_PROMPT", "").strip().lower() in {"on", "true", "1", "yes"}


def build_runtime_budget() -> tuple[int, float]:
    """Return the step and timeout budget the API runs with.

    The budget has to fit inside the reservation lease.  A lease that
    expires while the run is still going would let a duplicate request
    take the turn over, and the duplicate would pay for a second model
    call -- the exact thing the reservation exists to prevent.
    """
    max_steps = read_positive_int("AGENT_MAX_STEPS", default=DEFAULT_AGENT_MAX_STEPS, upper=MAX_AGENT_MAX_STEPS)
    total_timeout = read_positive_float(
        "AGENT_TOTAL_TIMEOUT_SECONDS",
        default=DEFAULT_AGENT_TOTAL_TIMEOUT_SECONDS,
        upper=MAX_AGENT_TOTAL_TIMEOUT_SECONDS,
    )
    lease = read_lease_seconds()
    if total_timeout + TURN_SUBMISSION_MARGIN_SECONDS >= lease:
        raise ValueError(
            "the run budget must be shorter than the reservation lease: "
            f"AGENT_TOTAL_TIMEOUT_SECONDS={total_timeout} plus a {TURN_SUBMISSION_MARGIN_SECONDS}s "
            f"submission margin must stay below TURN_RESERVATION_LEASE_SECONDS={lease}"
        )
    return max_steps, total_timeout


def build_tool_budgets(max_steps: int) -> tuple[int, int]:
    """Return the read and write budgets the API runs with.

    The tool budget is not one pool: a read answers a question and a
    write proposes a change to the world, so each risk level gets a
    quota of its own.  A write budget of zero turns the Agent into a
    reader that may not touch the world.
    """
    read_budget = read_non_negative_int(
        "AGENT_MAX_READ_TOOL_CALLS",
        default=max_steps,
        upper=MAX_AGENT_TOOL_BUDGET,
    )
    write_budget = read_non_negative_int(
        "AGENT_MAX_WRITE_PROPOSALS",
        default=DEFAULT_AGENT_MAX_WRITE_PROPOSALS,
        upper=MAX_AGENT_TOOL_BUDGET,
    )
    return read_budget, write_budget


def create_app(
    *,
    model: AgentModel | None = None,
    database_url: str | None = None,
    create_schema: bool = False,
    retriever: Any | None = None,
    env_file: Path | None = None,
) -> FastAPI:
    """Build the API.

    ``env_file`` is the repository's own environment file.  When it is
    given, its settings are read into the process before the app is
    built, so the service picks up the developer's configuration
    without exporting it by hand.  The process environment still wins:
    an exported variable is a deliberate override of the file.
    """
    if env_file is not None:
        load_env_file(env_file)
    app = FastAPI(title="StoryWeaver API", version="1.1.0")
    model = model or _build_default_model()
    app.state.model = model
    app.state.model_is_live = model_is_live(model)
    retriever = retriever or _build_default_retriever()
    database_url = database_url or os.getenv("DATABASE_URL") or ""
    if database_url:
        engine = create_database_engine(database_url)
        if create_schema:
            Base.metadata.create_all(engine)

        def uow_factory() -> SqlAlchemyUnitOfWork:
            return SqlAlchemyUnitOfWork(engine)

        app.state.storage_backend = "sqlalchemy"
    else:
        uow_factory = create_in_memory_uow_factory()
        app.state.storage_backend = "in_memory_demo"

    max_steps, total_timeout = build_runtime_budget()
    read_budget, write_budget = build_tool_budgets(max_steps)
    lease = read_lease_seconds()
    prompt_enabled = read_runtime_prompt_enabled()

    def runtime_factory() -> AgentRuntime:
        definitions = default_world_tools()
        if retriever is not None:
            definitions.append(lore_tool())
        registry = ToolRegistry(definitions)
        system_prompt = None
        prompt_version = None
        if prompt_enabled:
            system_prompt = build_runtime_prompt(registry.schemas(), max_steps=max_steps)
            prompt_version = RUNTIME_PROMPT_VERSION
        return AgentRuntime(
            model,
            registry,
            max_steps=max_steps,
            read_tool_budget=read_budget,
            write_tool_budget=write_budget,
            total_timeout_seconds=total_timeout,
            system_prompt=system_prompt,
            prompt_version=prompt_version,
        )

    app.state.uow_factory = uow_factory
    app.state.runtime_factory = runtime_factory
    app.state.ingestion = LoreIngestionService(retriever, uow_factory) if retriever is not None else None
    # Readers only see what the document table has published; the vector
    # index is a projection of it.
    lore_search = LoreSearchService(retriever, PublishedVersions(uow_factory)) if retriever is not None else None
    app.state.lore_search = lore_search

    sessions = SessionService(
        uow_factory=uow_factory,
        runtime_factory=runtime_factory,
        retriever=lore_search,
        reservation_lease_seconds=lease,
    )
    confirmations = ConfirmationService(uow_factory=uow_factory)
    app.state.sessions = sessions
    app.state.confirmations = confirmations

    @app.exception_handler(ApplicationError)
    async def application_error_handler(request: Request, exc: ApplicationError):
        trace_id = exc.trace_id or _trace_id(request)
        body = ErrorBody(code=exc.code, message=exc.message, trace_id=trace_id)
        return JSONResponse(status_code=ERROR_STATUS.get(exc.code, 400), content=body.model_dump(mode="json"))

    @app.exception_handler(TurnInProgress)
    async def turn_in_progress_handler(request: Request, exc: TurnInProgress):
        # The request is not refused: it is already running.  The client
        # follows the run that holds it instead of paying for a second
        # model call.
        trace_id = exc.trace_id or _trace_id(request)
        body = TurnAcceptedResponse(run_id=exc.run_id, trace_id=trace_id)
        return JSONResponse(
            status_code=202,
            content=body.model_dump(mode="json"),
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        trace_id = _trace_id(request)
        body = ErrorBody(code="http_error", message=str(exc.detail), trace_id=trace_id)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        trace_id = _trace_id(request)
        details = [{"field": ".".join(str(part) for part in item.get("loc", [])), "reason": item.get("msg", "invalid value")} for item in exc.errors()]
        body = ErrorBody(code="validation_error", message="Request validation failed", trace_id=trace_id, details=details)
        return JSONResponse(status_code=422, content=body.model_dump(mode="json"))

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        # An unexpected failure is reported with the same envelope as the
        # known ones; the internal reason stays in the log.
        trace_id = _trace_id(request)
        logger.error("unhandled error: trace_id=%s reason=%s", trace_id, safe_reason(exc))
        body = ErrorBody(code="internal_error", message="Internal server error", trace_id=trace_id)
        return JSONResponse(status_code=500, content=body.model_dump(mode="json"))

    @app.get("/health/live")
    async def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready():
        return {"status": "ready", "database": app.state.storage_backend, "vector_store": "configured" if retriever else "in_memory_demo"}

    @app.post("/api/v1/worlds/{world_id}/documents", status_code=201)
    async def upload_lore_document(world_id: str, request: Request):
        trace_id = _trace_id(request)
        if app.state.ingestion is None:
            raise ApplicationError("retrieval_unavailable", "Lore ingestion is not configured", trace_id=trace_id)
        document_id = request.headers.get("X-Document-Id")
        filename = request.headers.get("X-Filename")
        media_type = request.headers.get("Content-Type", "text/plain").split(";", 1)[0].strip()
        if not document_id or not filename:
            raise ApplicationError("invalid_document_metadata", "X-Document-Id and X-Filename are required", trace_id=trace_id)
        if media_type not in {"text/plain", "text/markdown"}:
            raise ApplicationError("unsupported_media_type", "Only text/plain and text/markdown are supported by the lightweight parser", trace_id=trace_id)
        outcome = app.state.ingestion.ingest(world_id=world_id, document_id=document_id, filename=filename, content=await request.body(), media_type=media_type)
        if outcome.status.value == "failed":
            # The reason stays in the document record and in the log; the
            # client receives a stable message and the trace id.
            logger.error(
                "document indexing failed: trace_id=%s version_id=%s reason=%s",
                trace_id, outcome.version_id, outcome.error,
            )
            raise ApplicationError("document_index_failed", "Document indexing failed", trace_id=trace_id)
        return {"version_id": outcome.version_id, "status": outcome.status.value, "chunk_count": outcome.chunk_count, "already_indexed": outcome.already_indexed, "warnings": outcome.warnings}

    @app.get("/api/v1/worlds/{world_id}/documents")
    async def list_lore_documents(world_id: str):
        with app.state.uow_factory() as uow:
            return {"documents": [record.model_dump(mode="json") for record in uow.documents.list(world_id)]}

    @app.get("/api/v1/worlds/{world_id}/lore/search")
    async def search_lore(world_id: str, request: Request):
        trace_id = _trace_id(request)
        if app.state.lore_search is None:
            raise ApplicationError("retrieval_unavailable", "Lore retrieval is not configured", trace_id=trace_id)
        query = request.query_params.get("q", "")
        try:
            top_k = int(request.query_params.get("top_k", "5"))
            context = app.state.lore_search.search(query, world_id=world_id, top_k=top_k)
        except ValueError as exc:
            raise ApplicationError("invalid_retrieval_query", str(exc), trace_id=trace_id)
        except Exception as exc:
            # A broken vector store is not the same as "no evidence".
            logger.error("lore search failed: trace_id=%s reason=%s", trace_id, safe_reason(exc))
            raise ApplicationError("retrieval_failed", "Lore retrieval failed", trace_id=trace_id)
        return context.model_dump(mode="json")

    @app.post("/api/v1/sessions", response_model=SessionResponse, status_code=201)
    async def create_session(payload: CreateSessionRequest):
        summary = sessions.create_session(genre=payload.genre, user_id=payload.user_id)
        return SessionResponse(
            session_id=summary.session_id,
            genre=summary.genre,
            world_version=summary.world_version,
            created_at=summary.created_at,
        )

    @app.get("/api/v1/sessions/{session_id}", response_model=SessionResponse)
    async def get_session(session_id: str, request: Request):
        summary = sessions.get_session(session_id, trace_id=_trace_id(request))
        return SessionResponse(
            session_id=summary.session_id,
            genre=summary.genre,
            world_version=summary.world_version,
            created_at=summary.created_at,
        )

    @app.post(
        "/api/v1/sessions/{session_id}/turns",
        response_model=TurnResponse,
        responses={
            202: {
                "model": TurnAcceptedResponse,
                "description": "The same request is already being processed.",
            },
            409: {
                "model": ErrorBody,
                "description": "The idempotency key was reused with a different content, or the outcome of the previous attempt is unknown.",
            },
        },
    )
    async def submit_turn(session_id: str, payload: TurnRequest, request: Request, idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
        outcome = sessions.submit_turn(
            session_id=session_id,
            message=payload.message,
            trace_id=_trace_id(request),
            idempotency_key=idempotency_key,
        )
        # The stored snapshot also carries the events; the response contract
        # does not expose them.
        return TurnResponse.model_validate(outcome)

    @app.get("/api/v1/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request):
        events = sessions.run_events(run_id, trace_id=_trace_id(request))

        async def stream():
            for item in events:
                name = item.get("event", "stage")
                yield f"event: {name}\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/v1/runs/{run_id}/trace")
    async def get_trace(run_id: str, request: Request):
        trace = sessions.run_trace(run_id, trace_id=_trace_id(request))
        return {
            "run_id": trace.run_id,
            "trace_id": trace.trace_id,
            "state": trace.state,
            "step_count": trace.step_count,
            "termination_reason": trace.termination_reason,
            "events": trace.events,
        }

    @app.post("/api/v1/confirmations/{confirmation_id}/approve", response_model=ConfirmationResponse)
    async def approve(confirmation_id: str, request: Request):
        outcome = confirmations.act(confirmation_id, approve=True, trace_id=_trace_id(request))
        return ConfirmationResponse(
            confirmation_id=outcome.confirmation_id,
            status=outcome.status,
            world_version=outcome.world_version,
        )

    @app.post("/api/v1/confirmations/{confirmation_id}/reject", response_model=ConfirmationResponse)
    async def reject(confirmation_id: str, request: Request):
        outcome = confirmations.act(confirmation_id, approve=False, trace_id=_trace_id(request))
        return ConfirmationResponse(
            confirmation_id=outcome.confirmation_id,
            status=outcome.status,
            world_version=outcome.world_version,
        )

    return app


def __getattr__(name: str) -> Any:
    """Build the ASGI app when the server asks for it.

    The server is the one process that should read the developer's
    environment file.  A test that imports this module must not
    inherit the developer's provider configuration, so the file is
    read here rather than when the module is imported.
    """
    if name != "app":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    application = create_app(env_file=project_env_file())
    globals()["app"] = application
    return application
