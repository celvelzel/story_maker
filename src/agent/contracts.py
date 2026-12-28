"""Stable, JSON-serialisable contracts shared by Agent/API/Persistence."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def proposal_digest(arguments: Mapping[str, Any]) -> str:
    """Return the digest that binds a confirmation proposal to its arguments.

    This is the single source of truth for the proposal hash: the write tool
    produces it and the API verifies it. The serialisation is part of the
    persisted contract, so the format must not change without a data migration.
    """
    canonical = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RunState(StrEnum):
    RUNNING = "running"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TerminationReason(StrEnum):
    FINAL_ANSWER = "final_answer"
    MAX_STEPS = "max_steps"
    TOOL_BUDGET_EXHAUSTED = "tool_budget_exhausted"
    TOTAL_TIMEOUT = "total_timeout"
    MODEL_ERROR = "model_error"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    PERMISSION_DENIED = "permission_denied"
    TOOL_TIMEOUT = "tool_timeout"
    TOOL_ERROR = "tool_error"
    CONFIRMATION_REJECTED = "confirmation_rejected"
    CONFIRMATION_EXPIRED = "confirmation_expired"


class AgentErrorObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=80)
    stage: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=500)
    retryable: bool = False
    details: Dict[str, Any] = Field(default_factory=dict)


class Usage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class ModelToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=160)
    name: str = Field(min_length=1, max_length=120)
    arguments_raw: str = "{}"


def openai_tool_calls(calls: Sequence[ModelToolCall]) -> List[Dict[str, Any]]:
    """Return the tool calls in the shape the chat completion API expects.

    The provider only accepts a tool result when it can see the assistant
    turn that asked for the call, and each result must name the call it
    answers.  Both rules are the provider's protocol, not a local
    convention, so the conversion lives in one place.
    """
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments_raw or "{}"},
        }
        for call in calls
    ]


class ModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: Optional[str] = None
    tool_calls: List[ModelToolCall] = Field(default_factory=list)
    finish_reason: Optional[str] = None
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    supports_tools: Optional[bool] = None


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=160)
    name: str = Field(min_length=1, max_length=120)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    risk_level: str = "read"
    retryable: bool = False
    timeout_seconds: float = Field(default=10.0, gt=0, le=300)


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_call_id: str = Field(min_length=1, max_length=160)
    name: str
    ok: bool
    data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[AgentErrorObject] = None
    elapsed_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def error_required_for_failure(self) -> "ToolResult":
        if not self.ok and self.error is None:
            raise ValueError("failed tool result requires error")
        return self


class AgentRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    session_id: str
    trace_id: str
    state: RunState = RunState.RUNNING
    step_count: int = Field(default=0, ge=0)
    max_steps: int = Field(default=4, ge=1, le=100)
    idempotency_key: Optional[str] = Field(default=None, min_length=1, max_length=200)
    #: Digest of the request this run answers.  It binds an idempotency
    #: key to its content, so the same key with different content is
    #: refused instead of replayed.  Runs stored before the field existed
    #: carry no digest and are replayed as they are.
    request_fingerprint: Optional[str] = Field(default=None, max_length=64)
    #: Identity of one attempt on the run.  A retry of a failed turn
    #: keeps the run and gets a new attempt, so the owner of a
    #: reservation can be checked before it is written back.
    attempt_id: Optional[str] = Field(default=None, max_length=64)
    #: Which version of the runtime prompt contract the run was given.
    #: Runs made before the prompt existed carry none.
    prompt_version: Optional[str] = Field(default=None, max_length=40)
    response_payload: Dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=utc_now)
    deadline_at: Optional[datetime] = None
    termination_reason: Optional[TerminationReason] = None
    error: Optional[AgentErrorObject] = None


class ConfirmationProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_id: str
    run_id: str
    session_id: str
    tool_call_id: str
    tool_name: str
    canonical_arguments: Dict[str, Any]
    proposal_hash: str = Field(min_length=16, max_length=128)
    expected_world_version: int = Field(ge=0)
    idempotency_key: str = Field(min_length=1, max_length=200)
    expires_at: datetime
    status: str = "pending"

    def expected_digest(self) -> str:
        """Return the digest this proposal must carry."""
        return proposal_digest(self.canonical_arguments)

    def digest_matches(self) -> bool:
        """Return whether the stored hash still matches the stored arguments."""
        return self.proposal_hash == self.expected_digest()
