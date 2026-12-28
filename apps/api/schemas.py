"""Public API schemas and stable error body."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    field: Optional[str] = None
    reason: str


class ErrorBody(BaseModel):
    code: str
    message: str
    trace_id: str
    details: List[ErrorDetail] = Field(default_factory=list)


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    genre: str = Field(default="fantasy", min_length=1, max_length=80)
    user_id: Optional[str] = Field(default=None, max_length=160)


class SessionResponse(BaseModel):
    session_id: str
    genre: str
    world_version: int
    created_at: datetime


class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=20_000)


class TurnResponse(BaseModel):
    run_id: str
    trace_id: str
    state: str
    termination_reason: Optional[str] = None
    text: Optional[str] = None
    confirmation: Optional[Dict[str, Any]] = None
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)


class TurnAcceptedResponse(BaseModel):
    """The answer to a request that is already being processed.

    The client gets the run that holds the request and waits for it
    instead of starting a second one.
    """

    run_id: str
    trace_id: str
    status: str = "in_progress"
    state: str = "running"
    message: str = "The request is already being processed"


class ConfirmationResponse(BaseModel):
    confirmation_id: str
    status: str
    world_version: Optional[int] = None
