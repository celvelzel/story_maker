"""Persistence DTOs and repository protocols (F03).

Implementations may use PostgreSQL, SQLite or an in-memory fake, but callers only
depend on these ports. External calls must happen outside the transaction scope.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.agent.contracts import AgentRun, ConfirmationProposal


class ConfirmationAlreadyActed(ValueError):
    """The confirmation was acted on before and cannot be acted on again.

    A concurrent approval and rejection both pass the first check; the
    repository decides which one wins, and the loser sees this error.
    """


class DuplicateIdempotencyKey(ValueError):
    """The session already has a run with this idempotency key."""


class SessionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    user_id: Optional[str] = None
    genre: str = "fantasy"
    world_version: int = Field(default=0, ge=0)
    created_at: datetime
    updated_at: datetime


class MessageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_id: str
    session_id: str
    role: str
    content: str
    created_at: datetime
    run_id: Optional[str] = None


class ToolCallRecord(BaseModel):
    """Private audit metadata for one tool attempt."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    call_id: str
    name: str
    risk_level: str = "unknown"
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    created_at: datetime


class WorldStateRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    version: int = Field(ge=0)
    snapshot: Dict[str, Any]
    updated_at: datetime


class ConfirmationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal: ConfirmationProposal
    created_at: datetime
    acted_at: Optional[datetime] = None


class DocumentVersionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str
    world_id: str
    document_id: str
    filename: str
    media_type: str
    status: str
    checksum: str
    config_fingerprint: str
    error: Optional[str] = None
    created_at: datetime


class SessionRepository(Protocol):
    def create(self, record: SessionRecord) -> SessionRecord: ...
    def get(self, session_id: str) -> Optional[SessionRecord]: ...
    def save(self, record: SessionRecord) -> SessionRecord: ...


class MessageRepository(Protocol):
    def append(self, record: MessageRecord) -> MessageRecord: ...
    def recent(self, session_id: str, limit: int) -> Sequence[MessageRecord]: ...


class RunRepository(Protocol):
    def create(self, run: AgentRun) -> AgentRun: ...
    def get(self, run_id: str) -> Optional[AgentRun]: ...
    def update(self, run: AgentRun) -> AgentRun: ...
    def find_by_idempotency(self, session_id: str, idempotency_key: str) -> Optional[AgentRun]: ...
    def record_tool_call(self, record: ToolCallRecord) -> ToolCallRecord: ...
    def list_tool_calls(self, run_id: str) -> Sequence[ToolCallRecord]: ...


class WorldStateRepository(Protocol):
    def get(self, session_id: str) -> Optional[WorldStateRecord]: ...
    def save(self, record: WorldStateRecord, *, expected_version: int) -> WorldStateRecord: ...


class ConfirmationRepository(Protocol):
    def create(self, record: ConfirmationRecord) -> ConfirmationRecord: ...
    def get(self, confirmation_id: str) -> Optional[ConfirmationRecord]: ...
    def act_once(self, confirmation_id: str, *, status: str, acted_at: datetime) -> ConfirmationRecord: ...


class DocumentRepository(Protocol):
    def lock_document(self, world_id: str, document_id: str) -> None:
        """Serialize document changes until the end of this transaction."""
        ...

    def create(self, record: DocumentVersionRecord) -> DocumentVersionRecord: ...
    def get(self, version_id: str) -> Optional[DocumentVersionRecord]: ...
    def find_active(self, world_id: str, document_id: str, checksum: str, config_fingerprint: str) -> Optional[DocumentVersionRecord]: ...
    def list(self, world_id: str, *, document_id: str | None = None) -> Sequence[DocumentVersionRecord]: ...
    def update_status(self, version_id: str, *, status: str, error: Optional[str] = None) -> DocumentVersionRecord: ...


class UnitOfWork(Protocol):
    sessions: SessionRepository
    messages: MessageRepository
    runs: RunRepository
    worlds: WorldStateRepository
    confirmations: ConfirmationRepository
    documents: DocumentRepository

    def __enter__(self) -> "UnitOfWork": ...
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
