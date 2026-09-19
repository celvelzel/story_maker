"""FastAPI boundary around the finite Agent runtime.

The default factory is intentionally offline and in-memory for local development
and tests. Production deployments can inject PostgreSQL/Qdrant/model adapters.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.agent.contracts import ModelResponse, RunState
from src.agent.model import AgentModel
from src.agent.runtime import AgentRuntime, RuntimeResult
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway

from .schemas import ConfirmationResponse, CreateSessionRequest, ErrorBody, SessionResponse, TurnRequest, TurnResponse


class LocalDemoModel:
    """Safe offline default; replace with OpenAICompatibleModel in deployment."""

    def complete(self, messages, tools=()):
        latest = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
        return ModelResponse(content=f"StoryWeaver received: {latest}", finish_reason="stop")


def create_app(*, model: AgentModel | None = None) -> FastAPI:
    app = FastAPI(title="StoryWeaver API", version="1.0.0")
    app.state.sessions: Dict[str, Dict[str, Any]] = {}
    app.state.runs: Dict[str, RuntimeResult] = {}
    app.state.confirmations: Dict[str, Dict[str, Any]] = {}
    app.state.runtime_factory = lambda: AgentRuntime(model or LocalDemoModel(), ToolRegistry(default_world_tools()))

    def error(code: str, message: str, trace_id: str, status: int = 400, details=None):
        raise HTTPException(status_code=status, detail=ErrorBody(code=code, message=message, trace_id=trace_id, details=details or []).model_dump(mode="json"))

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        # Keep FastAPI's public error envelope stable even for route errors.
        if isinstance(exc.detail, dict) and {"code", "message", "trace_id"}.issubset(exc.detail):
            return __import__("fastapi").responses.JSONResponse(status_code=exc.status_code, content=exc.detail)
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        body = ErrorBody(code="http_error", message=str(exc.detail), trace_id=trace_id)
        return __import__("fastapi").responses.JSONResponse(status_code=exc.status_code, content=body.model_dump(mode="json"))

    @app.get("/health/live")
    async def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready():
        return {"status": "ready", "database": "in_memory_demo", "vector_store": "in_memory_demo"}

    @app.post("/api/v1/sessions", response_model=SessionResponse, status_code=201)
    async def create_session(payload: CreateSessionRequest):
        now = datetime.now(timezone.utc)
        session_id = str(uuid4())
        app.state.sessions[session_id] = {"genre": payload.genre, "user_id": payload.user_id, "created_at": now, "world": WorldStateGateway(), "messages": [], "idempotency": {}}
        return SessionResponse(session_id=session_id, genre=payload.genre, world_version=0, created_at=now)

    @app.get("/api/v1/sessions/{session_id}", response_model=SessionResponse)
    async def get_session(session_id: str, request: Request):
        session = app.state.sessions.get(session_id)
        if not session:
            error("not_found", "Session not found", request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}"), 404)
        return SessionResponse(session_id=session_id, genre=session["genre"], world_version=session["world"].version, created_at=session["created_at"])

    @app.post("/api/v1/sessions/{session_id}/turns", response_model=TurnResponse)
    async def submit_turn(session_id: str, payload: TurnRequest, request: Request, idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        session = app.state.sessions.get(session_id)
        if not session:
            error("not_found", "Session not found", trace_id, 404)
        if idempotency_key and idempotency_key in session["idempotency"]:
            return session["idempotency"][idempotency_key]
        run_id = str(uuid4())
        result = app.state.runtime_factory().run(session_id=session_id, user_input=payload.message, tool_context=ToolContext(session_id, run_id, session["world"], trace_id), recent_messages=session["messages"][-6:])
        app.state.runs[result.run.run_id] = result
        session["messages"].append({"role": "user", "content": payload.message})
        if result.text:
            session["messages"].append({"role": "assistant", "content": result.text})
        if result.confirmation:
            app.state.confirmations[result.confirmation["confirmation_id"]] = {"session_id": session_id, "run_id": result.run.run_id, "proposal": result.confirmation, "status": "pending"}
        response = TurnResponse(run_id=result.run.run_id, trace_id=result.run.trace_id, state=result.run.state.value, termination_reason=result.run.termination_reason.value if result.run.termination_reason else None, text=result.text, confirmation=result.confirmation, tool_results=[item.model_dump(mode="json") for item in result.tool_results])
        if idempotency_key:
            session["idempotency"][idempotency_key] = response
        return response

    @app.get("/api/v1/runs/{run_id}/events")
    async def run_events(run_id: str):
        result = app.state.runs.get(run_id)
        if not result:
            raise HTTPException(status_code=404, detail="Run not found")
        events = [
            {"event": "run_started", "data": {"run_id": run_id, "trace_id": result.run.trace_id}},
            {"event": "completed" if result.run.state == RunState.COMPLETED else "failed", "data": {"state": result.run.state.value, "termination_reason": result.run.termination_reason.value if result.run.termination_reason else None}},
        ]
        async def stream():
            for item in events:
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/v1/runs/{run_id}/trace")
    async def get_trace(run_id: str):
        result = app.state.runs.get(run_id)
        if not result:
            raise HTTPException(status_code=404, detail="Run not found")
        return {"run_id": run_id, "trace_id": result.run.trace_id, "state": result.run.state.value, "step_count": result.run.step_count, "termination_reason": result.run.termination_reason.value if result.run.termination_reason else None}

    async def act_on_confirmation(confirmation_id: str, approve: bool, request: Request):
        item = app.state.confirmations.get(confirmation_id)
        trace_id = request.headers.get("X-Trace-Id", f"trace_{uuid4().hex}")
        if not item:
            error("not_found", "Confirmation not found", trace_id, 404)
        if item["status"] != "pending":
            error("confirmation_already_acted", "Confirmation can only be acted once", trace_id, 409)
        if not approve:
            item["status"] = "rejected"
            return ConfirmationResponse(confirmation_id=confirmation_id, status="rejected")
        proposal = item["proposal"]
        session = app.state.sessions[item["session_id"]]
        args = dict(proposal["canonical_arguments"])
        expected_version = int(args.pop("expected_world_version"))
        args.pop("idempotency_key", None)
        operation = args
        try:
            state = session["world"].apply_operations([operation], expected_version=expected_version)
        except ValueError as exc:
            error("world_version_conflict", str(exc), trace_id, 409)
        item["status"] = "approved"
        return ConfirmationResponse(confirmation_id=confirmation_id, status="approved", world_version=state["world_version"])

    @app.post("/api/v1/confirmations/{confirmation_id}/approve", response_model=ConfirmationResponse)
    async def approve(confirmation_id: str, request: Request):
        return await act_on_confirmation(confirmation_id, True, request)

    @app.post("/api/v1/confirmations/{confirmation_id}/reject", response_model=ConfirmationResponse)
    async def reject(confirmation_id: str, request: Request):
        return await act_on_confirmation(confirmation_id, False, request)

    return app


app = create_app()
