"""Repository adapters for the platform persistence ports.

The in-memory adapter is used by offline tests and the local demo.  The
SQLAlchemy adapter uses the same DTOs and optimistic-version rules, so the
Agent/API layers do not need to know which database is behind them.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from threading import RLock
from typing import Any, Callable, Dict, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.agent.contracts import AgentRun, ConfirmationProposal, ToolCall, ToolResult

from .models import (
    AgentRunModel,
    ConfirmationModel,
    DocumentModel,
    MessageModel,
    SessionModel,
    ToolCallModel,
    WorldStateModel,
)
from .ports import (
    ConfirmationRecord,
    DocumentVersionRecord,
    MessageRecord,
    SessionRecord,
    ToolCallRecord,
    UnitOfWork,
    WorldStateRecord,
)


class InMemoryState:
    """Shared state behind the in-memory repositories.

    The state is public so that an application entry point can build a
    factory over one shared set of repositories without reaching into
    private module internals.
    """

    def __init__(self) -> None:
        self.lock = RLock()
        self.sessions: Dict[str, SessionRecord] = {}
        self.messages: Dict[str, list[MessageRecord]] = {}
        self.runs: Dict[str, AgentRun] = {}
        self.tool_calls: Dict[str, ToolCallRecord] = {}
        self.worlds: Dict[str, WorldStateRecord] = {}
        self.confirmations: Dict[str, ConfirmationRecord] = {}
        self.documents: Dict[str, DocumentVersionRecord] = {}


class _MemorySessions:
    def __init__(self, state: InMemoryState):
        self.state = state

    def create(self, record: SessionRecord) -> SessionRecord:
        with self.state.lock:
            if record.session_id in self.state.sessions:
                raise ValueError("session already exists")
            self.state.sessions[record.session_id] = record.model_copy(deep=True)
            return record.model_copy(deep=True)

    def get(self, session_id: str) -> Optional[SessionRecord]:
        with self.state.lock:
            record = self.state.sessions.get(session_id)
            return record.model_copy(deep=True) if record else None

    def save(self, record: SessionRecord) -> SessionRecord:
        with self.state.lock:
            if record.session_id not in self.state.sessions:
                raise ValueError("session does not exist")
            self.state.sessions[record.session_id] = record.model_copy(deep=True)
            return record.model_copy(deep=True)


class _MemoryMessages:
    def __init__(self, state: InMemoryState):
        self.state = state

    def append(self, record: MessageRecord) -> MessageRecord:
        with self.state.lock:
            self.state.messages.setdefault(record.session_id, []).append(record.model_copy(deep=True))
            return record.model_copy(deep=True)

    def recent(self, session_id: str, limit: int):
        with self.state.lock:
            records = self.state.messages.get(session_id, [])[-max(0, limit):]
            return [record.model_copy(deep=True) for record in records]


class _MemoryRuns:
    def __init__(self, state: InMemoryState):
        self.state = state

    def create(self, run: AgentRun) -> AgentRun:
        with self.state.lock:
            if run.run_id in self.state.runs:
                raise ValueError("run already exists")
            self.state.runs[run.run_id] = run.model_copy(deep=True)
            return run.model_copy(deep=True)

    def get(self, run_id: str) -> Optional[AgentRun]:
        with self.state.lock:
            run = self.state.runs.get(run_id)
            return run.model_copy(deep=True) if run else None

    def update(self, run: AgentRun) -> AgentRun:
        with self.state.lock:
            if run.run_id not in self.state.runs:
                raise ValueError("run does not exist")
            self.state.runs[run.run_id] = run.model_copy(deep=True)
            return run.model_copy(deep=True)

    def find_by_idempotency(self, session_id: str, idempotency_key: str) -> Optional[AgentRun]:
        with self.state.lock:
            for run in self.state.runs.values():
                if run.session_id == session_id and run.idempotency_key == idempotency_key:
                    return run.model_copy(deep=True)
        return None

    def record_tool_call(self, record: ToolCallRecord) -> ToolCallRecord:
        with self.state.lock:
            self.state.tool_calls[record.tool_call.id] = record.model_copy(deep=True)
            return record.model_copy(deep=True)


class _MemoryWorlds:
    def __init__(self, state: InMemoryState):
        self.state = state

    def get(self, session_id: str) -> Optional[WorldStateRecord]:
        with self.state.lock:
            record = self.state.worlds.get(session_id)
            return record.model_copy(deep=True) if record else None

    def save(self, record: WorldStateRecord, *, expected_version: int) -> WorldStateRecord:
        with self.state.lock:
            current = self.state.worlds.get(record.session_id)
            current_version = current.version if current else 0
            if current_version != expected_version:
                raise ValueError(f"world version conflict: expected {expected_version}, current {current_version}")
            self.state.worlds[record.session_id] = record.model_copy(deep=True)
            return record.model_copy(deep=True)


class _MemoryConfirmations:
    def __init__(self, state: InMemoryState):
        self.state = state

    def create(self, record: ConfirmationRecord) -> ConfirmationRecord:
        with self.state.lock:
            if record.proposal.confirmation_id in self.state.confirmations:
                raise ValueError("confirmation already exists")
            self.state.confirmations[record.proposal.confirmation_id] = record.model_copy(deep=True)
            return record.model_copy(deep=True)

    def get(self, confirmation_id: str) -> Optional[ConfirmationRecord]:
        with self.state.lock:
            record = self.state.confirmations.get(confirmation_id)
            return record.model_copy(deep=True) if record else None

    def act_once(self, confirmation_id: str, *, status: str, acted_at: datetime) -> ConfirmationRecord:
        with self.state.lock:
            record = self.state.confirmations.get(confirmation_id)
            if record is None:
                raise ValueError("confirmation not found")
            if record.proposal.status != "pending" or record.acted_at is not None:
                raise ValueError("confirmation can only be acted once")
            acted = record.model_copy(deep=True)
            acted.proposal = acted.proposal.model_copy(update={"status": status})
            acted.acted_at = acted_at
            self.state.confirmations[confirmation_id] = acted
            return acted.model_copy(deep=True)


class _MemoryDocuments:
    def __init__(self, state: InMemoryState):
        self.state = state

    def create(self, record: DocumentVersionRecord) -> DocumentVersionRecord:
        with self.state.lock:
            if record.version_id in self.state.documents:
                raise ValueError("document version already exists")
            self.state.documents[record.version_id] = record.model_copy(deep=True)
            return record.model_copy(deep=True)

    def get(self, version_id: str) -> Optional[DocumentVersionRecord]:
        with self.state.lock:
            record = self.state.documents.get(version_id)
            return record.model_copy(deep=True) if record else None

    def find_active(self, world_id: str, document_id: str, checksum: str, config_fingerprint: str) -> Optional[DocumentVersionRecord]:
        with self.state.lock:
            for record in self.state.documents.values():
                if (record.world_id, record.document_id, record.checksum, record.config_fingerprint, record.status) == (world_id, document_id, checksum, config_fingerprint, "active"):
                    return record.model_copy(deep=True)
        return None

    def list(self, world_id: str):
        with self.state.lock:
            return [record.model_copy(deep=True) for record in self.state.documents.values() if record.world_id == world_id]

    def update_status(self, version_id: str, *, status: str, error: Optional[str] = None) -> DocumentVersionRecord:
        with self.state.lock:
            record = self.state.documents.get(version_id)
            if record is None:
                raise ValueError("document version not found")
            updated = record.model_copy(update={"status": status, "error": error})
            self.state.documents[version_id] = updated
            return updated.model_copy(deep=True)


class InMemoryUnitOfWork:
    """Shared in-memory repositories with atomic check/update operations."""

    def __init__(self, state: InMemoryState | None = None):
        state = state or InMemoryState()
        self.sessions = _MemorySessions(state)
        self.messages = _MemoryMessages(state)
        self.runs = _MemoryRuns(state)
        self.worlds = _MemoryWorlds(state)
        self.confirmations = _MemoryConfirmations(state)
        self.documents = _MemoryDocuments(state)

    def __enter__(self) -> "InMemoryUnitOfWork":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        return None

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None


def create_in_memory_uow_factory() -> Callable[[], InMemoryUnitOfWork]:
    """Return a factory over one shared in-memory state.

    Every call returns a new unit of work, but all of them read and write
    the same repositories, which is what the offline demo needs to keep a
    session alive between requests.
    """
    state = InMemoryState()
    return lambda: InMemoryUnitOfWork(state)


def _session_record(row: SessionModel) -> SessionRecord:
    return SessionRecord(session_id=row.session_id, user_id=row.user_id, genre=row.genre, world_version=row.world_version, created_at=row.created_at, updated_at=row.updated_at)


class _SqlSessions:
    def __init__(self, db: Session):
        self.db = db

    def create(self, record: SessionRecord) -> SessionRecord:
        self.db.add(SessionModel(**record.model_dump()))
        self.db.flush()
        return record

    def get(self, session_id: str) -> Optional[SessionRecord]:
        row = self.db.get(SessionModel, session_id)
        return _session_record(row) if row else None

    def save(self, record: SessionRecord) -> SessionRecord:
        row = self.db.get(SessionModel, record.session_id)
        if row is None:
            raise ValueError("session does not exist")
        for key, value in record.model_dump().items():
            setattr(row, key, value)
        self.db.flush()
        return record


class _SqlMessages:
    def __init__(self, db: Session):
        self.db = db

    def append(self, record: MessageRecord) -> MessageRecord:
        self.db.add(MessageModel(**record.model_dump()))
        self.db.flush()
        return record

    def recent(self, session_id: str, limit: int):
        rows = self.db.scalars(select(MessageModel).where(MessageModel.session_id == session_id).order_by(MessageModel.created_at.desc()).limit(max(0, limit))).all()
        return [MessageRecord.model_validate({"message_id": row.message_id, "session_id": row.session_id, "role": row.role, "content": row.content, "created_at": row.created_at, "run_id": row.run_id}) for row in reversed(rows)]


def _run_record(row: AgentRunModel) -> AgentRun:
    return AgentRun.model_validate(row.payload)


class _SqlRuns:
    def __init__(self, db: Session):
        self.db = db

    def create(self, run: AgentRun) -> AgentRun:
        self.db.add(AgentRunModel(run_id=run.run_id, session_id=run.session_id, trace_id=run.trace_id, state=run.state.value, termination_reason=run.termination_reason.value if run.termination_reason else None, idempotency_key=run.idempotency_key, payload=run.model_dump(mode="json"), created_at=run.started_at))
        self.db.flush()
        return run

    def get(self, run_id: str) -> Optional[AgentRun]:
        row = self.db.get(AgentRunModel, run_id)
        return _run_record(row) if row else None

    def update(self, run: AgentRun) -> AgentRun:
        row = self.db.get(AgentRunModel, run.run_id)
        if row is None:
            raise ValueError("run does not exist")
        row.session_id = run.session_id
        row.trace_id = run.trace_id
        row.state = run.state.value
        row.termination_reason = run.termination_reason.value if run.termination_reason else None
        row.idempotency_key = run.idempotency_key
        row.payload = run.model_dump(mode="json")
        self.db.flush()
        return run

    def find_by_idempotency(self, session_id: str, idempotency_key: str) -> Optional[AgentRun]:
        row = self.db.scalar(select(AgentRunModel).where(AgentRunModel.session_id == session_id, AgentRunModel.idempotency_key == idempotency_key))
        return _run_record(row) if row else None

    def record_tool_call(self, record: ToolCallRecord) -> ToolCallRecord:
        self.db.add(ToolCallModel(call_id=record.tool_call.id, run_id=record.run_id, name=record.tool_call.name, arguments=record.tool_call.arguments, result=record.result.model_dump(mode="json") if record.result else None, idempotency_key=record.idempotency_key, created_at=record.created_at))
        self.db.flush()
        return record


class _SqlWorlds:
    def __init__(self, db: Session):
        self.db = db

    def get(self, session_id: str) -> Optional[WorldStateRecord]:
        row = self.db.get(WorldStateModel, session_id)
        if row is None:
            return None
        return WorldStateRecord(session_id=row.session_id, version=row.version, snapshot=deepcopy(row.snapshot), updated_at=row.updated_at)

    def save(self, record: WorldStateRecord, *, expected_version: int) -> WorldStateRecord:
        row = self.db.execute(select(WorldStateModel).where(WorldStateModel.session_id == record.session_id).with_for_update()).scalar_one_or_none()
        current_version = row.version if row else 0
        if current_version != expected_version:
            raise ValueError(f"world version conflict: expected {expected_version}, current {current_version}")
        if row is None:
            self.db.add(WorldStateModel(**record.model_dump()))
        else:
            row.version = record.version
            row.snapshot = deepcopy(record.snapshot)
            row.updated_at = record.updated_at
        self.db.flush()
        return record


def _confirmation_record(row: ConfirmationModel) -> ConfirmationRecord:
    return ConfirmationRecord(proposal=ConfirmationProposal.model_validate(row.proposal), created_at=row.created_at, acted_at=row.acted_at)


class _SqlConfirmations:
    def __init__(self, db: Session):
        self.db = db

    def create(self, record: ConfirmationRecord) -> ConfirmationRecord:
        proposal = record.proposal
        self.db.add(ConfirmationModel(confirmation_id=proposal.confirmation_id, run_id=proposal.run_id, session_id=proposal.session_id, status=proposal.status, proposal=proposal.model_dump(mode="json"), created_at=record.created_at, acted_at=record.acted_at))
        self.db.flush()
        return record

    def get(self, confirmation_id: str) -> Optional[ConfirmationRecord]:
        row = self.db.get(ConfirmationModel, confirmation_id)
        return _confirmation_record(row) if row else None

    def act_once(self, confirmation_id: str, *, status: str, acted_at: datetime) -> ConfirmationRecord:
        row = self.db.execute(select(ConfirmationModel).where(ConfirmationModel.confirmation_id == confirmation_id).with_for_update()).scalar_one_or_none()
        if row is None:
            raise ValueError("confirmation not found")
        if row.status != "pending" or row.acted_at is not None:
            raise ValueError("confirmation can only be acted once")
        row.status = status
        row.proposal = {**row.proposal, "status": status}
        row.acted_at = acted_at
        self.db.flush()
        return _confirmation_record(row)


def _document_record(row: DocumentModel) -> DocumentVersionRecord:
    return DocumentVersionRecord(version_id=row.version_id, world_id=row.world_id, document_id=row.document_id, filename=row.filename, media_type=row.media_type, status=row.status, checksum=row.checksum, config_fingerprint=row.config_fingerprint, error=row.error, created_at=row.created_at)


class _SqlDocuments:
    def __init__(self, db: Session):
        self.db = db

    def create(self, record: DocumentVersionRecord) -> DocumentVersionRecord:
        self.db.add(DocumentModel(**record.model_dump()))
        self.db.flush()
        return record

    def get(self, version_id: str) -> Optional[DocumentVersionRecord]:
        row = self.db.get(DocumentModel, version_id)
        return _document_record(row) if row else None

    def find_active(self, world_id: str, document_id: str, checksum: str, config_fingerprint: str) -> Optional[DocumentVersionRecord]:
        row = self.db.scalar(select(DocumentModel).where(DocumentModel.world_id == world_id, DocumentModel.document_id == document_id, DocumentModel.checksum == checksum, DocumentModel.config_fingerprint == config_fingerprint, DocumentModel.status == "active"))
        return _document_record(row) if row else None

    def list(self, world_id: str):
        rows = self.db.scalars(select(DocumentModel).where(DocumentModel.world_id == world_id).order_by(DocumentModel.created_at.desc())).all()
        return [_document_record(row) for row in rows]

    def update_status(self, version_id: str, *, status: str, error: Optional[str] = None) -> DocumentVersionRecord:
        row = self.db.get(DocumentModel, version_id)
        if row is None:
            raise ValueError("document version not found")
        row.status = status
        row.error = error
        self.db.flush()
        return _document_record(row)


class SqlAlchemyUnitOfWork:
    def __init__(self, engine: Any):
        self._session_factory = sessionmaker(bind=engine, expire_on_commit=False, class_=Session)
        self.db: Session | None = None

    def __enter__(self) -> "SqlAlchemyUnitOfWork":
        self.db = self._session_factory()
        self.sessions = _SqlSessions(self.db)
        self.messages = _SqlMessages(self.db)
        self.runs = _SqlRuns(self.db)
        self.worlds = _SqlWorlds(self.db)
        self.confirmations = _SqlConfirmations(self.db)
        self.documents = _SqlDocuments(self.db)
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if self.db is not None:
            if exc_type is not None:
                self.db.rollback()
            self.db.close()
            self.db = None

    def commit(self) -> None:
        if self.db is None:
            raise RuntimeError("unit of work is not active")
        self.db.commit()

    def rollback(self) -> None:
        if self.db is not None:
            self.db.rollback()
