"""Repository adapters for the platform persistence ports.

The in-memory adapter is used by offline tests and the local demo.  The
SQLAlchemy adapter uses the same DTOs and optimistic-version rules, so the
Agent/API layers do not need to know which database is behind them.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from threading import RLock
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from src.agent.contracts import AgentRun, ConfirmationProposal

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
    ConfirmationAlreadyActed,
    ConfirmationRecord,
    DocumentVersionRecord,
    DuplicateIdempotencyKey,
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
        self._transaction_active = False
        self.sessions: Dict[str, SessionRecord] = {}
        self.messages: Dict[str, list[MessageRecord]] = {}
        self.runs: Dict[str, AgentRun] = {}
        self.tool_calls: Dict[str, ToolCallRecord] = {}
        self.worlds: Dict[str, WorldStateRecord] = {}
        self.confirmations: Dict[str, ConfirmationRecord] = {}
        self.documents: Dict[str, DocumentVersionRecord] = {}


class _UndoJournal:
    """Records how to undo the writes of one unit of work.

    The in-memory backend has to behave like the SQL one when a unit of
    work fails halfway: the writes it already made must disappear, and only
    the keys it touched, so a concurrent session keeps its own data.
    """

    def __init__(self) -> None:
        self._entries: list[Callable[[], None]] = []

    def record(self, undo: Callable[[], None]) -> None:
        self._entries.append(undo)

    def rollback(self) -> None:
        while self._entries:
            self._entries.pop()()

    def clear(self) -> None:
        self._entries.clear()


def _undo_restore(store: Dict[str, Any], key: str, previous: Any) -> None:
    """Put one key back to the value it had before this unit of work."""
    if previous is None:
        store.pop(key, None)
    else:
        store[key] = previous


def _undo_remove_item(items: list[Any], item: Any) -> None:
    """Remove one appended item again, matched by identity."""
    for index in range(len(items) - 1, -1, -1):
        if items[index] is item:
            del items[index]
            return


class _MemorySessions:
    def __init__(self, state: InMemoryState, undo: _UndoJournal):
        self.state = state
        self.undo = undo

    def create(self, record: SessionRecord) -> SessionRecord:
        with self.state.lock:
            if record.session_id in self.state.sessions:
                raise ValueError("session already exists")
            previous = self.state.sessions.get(record.session_id)
            self.state.sessions[record.session_id] = record.model_copy(deep=True)
            self.undo.record(lambda: _undo_restore(self.state.sessions, record.session_id, previous))
            return record.model_copy(deep=True)

    def get(self, session_id: str) -> Optional[SessionRecord]:
        with self.state.lock:
            record = self.state.sessions.get(session_id)
            return record.model_copy(deep=True) if record else None

    def save(self, record: SessionRecord) -> SessionRecord:
        with self.state.lock:
            if record.session_id not in self.state.sessions:
                raise ValueError("session does not exist")
            previous = self.state.sessions.get(record.session_id)
            self.state.sessions[record.session_id] = record.model_copy(deep=True)
            self.undo.record(lambda: _undo_restore(self.state.sessions, record.session_id, previous))
            return record.model_copy(deep=True)


class _MemoryMessages:
    def __init__(self, state: InMemoryState, undo: _UndoJournal):
        self.state = state
        self.undo = undo

    def append(self, record: MessageRecord) -> MessageRecord:
        with self.state.lock:
            stored = record.model_copy(deep=True)
            self.state.messages.setdefault(record.session_id, []).append(stored)
            self.undo.record(lambda: _undo_remove_item(self.state.messages.get(record.session_id, []), stored))
            return record.model_copy(deep=True)

    def recent(self, session_id: str, limit: int):
        with self.state.lock:
            records = self.state.messages.get(session_id, [])[-max(0, limit):]
            return [record.model_copy(deep=True) for record in records]


class _MemoryRuns:
    def __init__(self, state: InMemoryState, undo: _UndoJournal):
        self.state = state
        self.undo = undo

    def create(self, run: AgentRun) -> AgentRun:
        with self.state.lock:
            if run.run_id in self.state.runs:
                raise ValueError("run already exists")
            if run.idempotency_key and self._has_idempotency_key(run.session_id, run.idempotency_key):
                raise DuplicateIdempotencyKey("run already exists for this idempotency key")
            previous = self.state.runs.get(run.run_id)
            self.state.runs[run.run_id] = run.model_copy(deep=True)
            self.undo.record(lambda: _undo_restore(self.state.runs, run.run_id, previous))
            return run.model_copy(deep=True)

    def get(self, run_id: str) -> Optional[AgentRun]:
        with self.state.lock:
            run = self.state.runs.get(run_id)
            return run.model_copy(deep=True) if run else None

    def update(self, run: AgentRun) -> AgentRun:
        with self.state.lock:
            if run.run_id not in self.state.runs:
                raise ValueError("run does not exist")
            previous = self.state.runs.get(run.run_id)
            self.state.runs[run.run_id] = run.model_copy(deep=True)
            self.undo.record(lambda: _undo_restore(self.state.runs, run.run_id, previous))
            return run.model_copy(deep=True)

    def find_by_idempotency(self, session_id: str, idempotency_key: str) -> Optional[AgentRun]:
        with self.state.lock:
            for run in self.state.runs.values():
                if run.session_id == session_id and run.idempotency_key == idempotency_key:
                    return run.model_copy(deep=True)
        return None

    def record_tool_call(self, record: ToolCallRecord) -> ToolCallRecord:
        with self.state.lock:
            key = record.call_id
            if key in self.state.tool_calls:
                raise ValueError("Duplicate tool audit ID")
            self.state.tool_calls[key] = record.model_copy(deep=True)
            self.undo.record(lambda: self.state.tool_calls.pop(key, None))
            return record.model_copy(deep=True)

    def list_tool_calls(self, run_id: str) -> List[ToolCallRecord]:
        with self.state.lock:
            records = (record for record in self.state.tool_calls.values() if record.run_id == run_id)
            return [
                record.model_copy(deep=True)
                for record in sorted(records, key=lambda item: (item.created_at, item.call_id))
            ]

    def _has_idempotency_key(self, session_id: str, idempotency_key: str) -> bool:
        return any(
            run.session_id == session_id and run.idempotency_key == idempotency_key
            for run in self.state.runs.values()
        )


class _MemoryWorlds:
    def __init__(self, state: InMemoryState, undo: _UndoJournal):
        self.state = state
        self.undo = undo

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
            previous = self.state.worlds.get(record.session_id)
            self.state.worlds[record.session_id] = record.model_copy(deep=True)
            self.undo.record(lambda: _undo_restore(self.state.worlds, record.session_id, previous))
            return record.model_copy(deep=True)


class _MemoryConfirmations:
    def __init__(self, state: InMemoryState, undo: _UndoJournal):
        self.state = state
        self.undo = undo

    def create(self, record: ConfirmationRecord) -> ConfirmationRecord:
        with self.state.lock:
            if record.proposal.confirmation_id in self.state.confirmations:
                raise ValueError("confirmation already exists")
            previous = self.state.confirmations.get(record.proposal.confirmation_id)
            self.state.confirmations[record.proposal.confirmation_id] = record.model_copy(deep=True)
            self.undo.record(lambda: _undo_restore(self.state.confirmations, record.proposal.confirmation_id, previous))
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
                raise ConfirmationAlreadyActed("confirmation can only be acted once")
            previous = self.state.confirmations.get(confirmation_id)
            acted = record.model_copy(deep=True)
            acted.proposal = acted.proposal.model_copy(update={"status": status})
            acted.acted_at = acted_at
            self.state.confirmations[confirmation_id] = acted
            self.undo.record(lambda: _undo_restore(self.state.confirmations, confirmation_id, previous))
            return acted.model_copy(deep=True)


class _MemoryDocuments:
    def __init__(self, state: InMemoryState, undo: _UndoJournal):
        self.state = state
        self.undo = undo

    def lock_document(self, world_id: str, document_id: str) -> None:
        # The unit of work already holds the shared state lock.
        pass

    def create(self, record: DocumentVersionRecord) -> DocumentVersionRecord:
        with self.state.lock:
            if record.version_id in self.state.documents:
                raise ValueError("document version already exists")
            previous = self.state.documents.get(record.version_id)
            self.state.documents[record.version_id] = record.model_copy(deep=True)
            self.undo.record(lambda: _undo_restore(self.state.documents, record.version_id, previous))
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

    def list(self, world_id: str, *, document_id: str | None = None):
        with self.state.lock:
            return [
                record.model_copy(deep=True) for record in self.state.documents.values()
                if record.world_id == world_id and (document_id is None or record.document_id == document_id)
            ]

    def update_status(self, version_id: str, *, status: str, error: Optional[str] = None) -> DocumentVersionRecord:
        with self.state.lock:
            record = self.state.documents.get(version_id)
            if record is None:
                raise ValueError("document version not found")
            previous = self.state.documents.get(version_id)
            updated = record.model_copy(update={"status": status, "error": error})
            self.state.documents[version_id] = updated
            self.undo.record(lambda: _undo_restore(self.state.documents, version_id, previous))
            return updated.model_copy(deep=True)


class InMemoryUnitOfWork:
    """Shared in-memory repositories with atomic check/update operations.

    The unit of work behaves like the SQL one: writes become visible when
    the work is committed, and a unit of work that fails or is rolled back
    leaves no half-written state behind.
    """

    def __init__(self, state: InMemoryState | None = None):
        state = state or InMemoryState()
        self.state = state
        self._undo = _UndoJournal()
        self.sessions = _MemorySessions(state, self._undo)
        self.messages = _MemoryMessages(state, self._undo)
        self.runs = _MemoryRuns(state, self._undo)
        self.worlds = _MemoryWorlds(state, self._undo)
        self.confirmations = _MemoryConfirmations(state, self._undo)
        self.documents = _MemoryDocuments(state, self._undo)

    def __enter__(self) -> "InMemoryUnitOfWork":
        self.state.lock.acquire()
        if self.state._transaction_active:
            self.state.lock.release()
            raise RuntimeError("nested units of work on the same in-memory store are not supported")
        self.state._transaction_active = True
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        try:
            self.rollback()
        finally:
            self.state._transaction_active = False
            self.state.lock.release()

    def commit(self) -> None:
        self._undo.clear()

    def rollback(self) -> None:
        with self.state.lock:
            self._undo.rollback()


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
        if run.idempotency_key and self._has_idempotency_key(run.session_id, run.idempotency_key):
            raise DuplicateIdempotencyKey("run already exists for this idempotency key")
        self.db.add(AgentRunModel(run_id=run.run_id, session_id=run.session_id, trace_id=run.trace_id, state=run.state.value, termination_reason=run.termination_reason.value if run.termination_reason else None, idempotency_key=run.idempotency_key, payload=run.model_dump(mode="json"), created_at=run.started_at))
        try:
            self.db.flush()
        except IntegrityError as exc:
            raise DuplicateIdempotencyKey("run already exists for this idempotency key") from exc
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
        self.db.add(ToolCallModel(**record.model_dump()))
        self.db.flush()
        return record

    def list_tool_calls(self, run_id: str) -> List[ToolCallRecord]:
        query = select(ToolCallModel).where(ToolCallModel.run_id == run_id)
        rows = self.db.scalars(query.order_by(ToolCallModel.created_at, ToolCallModel.call_id)).all()
        return [_tool_call_record(row) for row in rows]

    def _has_idempotency_key(self, session_id: str, idempotency_key: str) -> bool:
        row = self.db.scalar(select(AgentRunModel.run_id).where(AgentRunModel.session_id == session_id, AgentRunModel.idempotency_key == idempotency_key))
        return row is not None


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


def _tool_call_record(row: ToolCallModel) -> ToolCallRecord:
    return ToolCallRecord(
        run_id=row.run_id,
        call_id=row.call_id,
        name=row.name,
        risk_level=row.risk_level,
        arguments=deepcopy(row.arguments),
        result=deepcopy(row.result),
        created_at=row.created_at.replace(tzinfo=timezone.utc) if row.created_at.tzinfo is None else row.created_at,
    )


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
            raise ConfirmationAlreadyActed("confirmation can only be acted once")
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

    def lock_document(self, world_id: str, document_id: str) -> None:
        # SQLite's first query already starts a write transaction. On
        # PostgreSQL, serialize this document even before any versions exist.
        if self.db.get_bind().dialect.name == "postgresql":
            key = sha256(f"{world_id}\0{document_id}".encode("utf-8")).digest()[:8]
            lock_id = int.from_bytes(key, byteorder="big", signed=True)
            self.db.execute(select(func.pg_advisory_xact_lock(lock_id)))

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

    def list(self, world_id: str, *, document_id: str | None = None):
        query = select(DocumentModel).where(DocumentModel.world_id == world_id)
        if document_id is not None:
            query = query.where(DocumentModel.document_id == document_id)
        rows = self.db.scalars(query.order_by(DocumentModel.created_at.desc())).all()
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
