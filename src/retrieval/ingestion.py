"""Versioned, deterministic lore ingestion orchestration."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, List
from uuid import uuid4

from src.persistence.ports import DocumentVersionRecord, UnitOfWork

from .chunker import DeterministicChunker
from .models import DocumentStatus
from .parser import DocumentParser
from .retriever import LoreRetriever


@dataclass(frozen=True)
class IngestionOutcome:
    version_id: str
    status: DocumentStatus
    chunk_count: int = 0
    already_indexed: bool = False
    error: str | None = None
    warnings: List[str] = field(default_factory=list)


class LoreIngestionService:
    """Keep document status transactions short around parser/vector work."""

    def __init__(
        self,
        retriever: LoreRetriever,
        uow_factory: Callable[[], UnitOfWork],
        *,
        parser: DocumentParser | None = None,
        chunker: DeterministicChunker | None = None,
    ):
        self.retriever = retriever
        self.uow_factory = uow_factory
        self.parser = parser or DocumentParser()
        self.chunker = chunker or DeterministicChunker()

    def ingest(self, *, world_id: str, document_id: str, filename: str, content: bytes, media_type: str = "text/plain") -> IngestionOutcome:
        checksum = hashlib.sha256(content).hexdigest()
        fingerprint = self.chunker.config_fingerprint
        with self.uow_factory() as uow:
            uow.documents.lock_document(world_id, document_id)
            existing = uow.documents.find_active(world_id, document_id, checksum, fingerprint)
            if existing:
                return IngestionOutcome(version_id=existing.version_id, status=DocumentStatus.ACTIVE, already_indexed=True)
            versions = uow.documents.list(world_id, document_id=document_id)
            failed = next((
                version for version in versions
                if version.status == DocumentStatus.FAILED.value
                and version.checksum == checksum and version.config_fingerprint == fingerprint
            ), None)
            if failed is not None:
                version_id = failed.version_id
                uow.documents.update_status(version_id, status=DocumentStatus.INDEXING.value)
            else:
                version_id = hashlib.sha256(f"{world_id}:{document_id}:{checksum}:{fingerprint}".encode("utf-8")).hexdigest()[:32]
                if uow.documents.get(version_id) is not None:
                    # A version can be published only once. An outstanding
                    # cleanup can still target it after it was superseded.
                    version_id = uuid4().hex
                uow.documents.create(DocumentVersionRecord(
                    version_id=version_id, world_id=world_id, document_id=document_id,
                    filename=filename, media_type=media_type, status=DocumentStatus.INDEXING.value,
                    checksum=checksum, config_fingerprint=fingerprint, created_at=self._now(),
                ))
            uow.commit()

        try:
            parsed = self.parser.parse(world_id=world_id, document_id=document_id, version_id=version_id, filename=filename, content=content, media_type=media_type)
            chunks = self.chunker.split(parsed)
            indexed = self.retriever.index(chunks)
            superseded = self._publish(world_id, document_id, version_id)
        except Exception as exc:
            message = str(exc)[:500]
            with self.uow_factory() as uow:
                uow.documents.lock_document(world_id, document_id)
                record = uow.documents.get(version_id)
                if record is not None and record.status == DocumentStatus.INDEXING.value:
                    uow.documents.update_status(version_id, status=DocumentStatus.FAILED.value, error=message)
                    uow.commit()
            return IngestionOutcome(version_id=version_id, status=DocumentStatus.FAILED, error=message)

        # The vectors of the previous version are removed outside the
        # transaction: a failure here leaves vectors behind that no reader
        # may see, because the document table decides what is visible.
        warnings: List[str] = []
        for old_version_id in superseded:
            try:
                self.retriever.remove_version(old_version_id)
            except Exception as exc:
                warnings.append(f"cleanup of version {old_version_id} failed: {exc}")
        return IngestionOutcome(version_id=version_id, status=DocumentStatus.ACTIVE, chunk_count=indexed, warnings=warnings)

    def _publish(self, world_id: str, document_id: str, version_id: str) -> List[str]:
        """Make the new version visible and the previous one invisible."""
        superseded: List[str] = []
        with self.uow_factory() as uow:
            uow.documents.lock_document(world_id, document_id)
            for record in uow.documents.list(world_id, document_id=document_id):
                if record.version_id != version_id and record.status == DocumentStatus.ACTIVE.value:
                    superseded.append(record.version_id)
                    uow.documents.update_status(record.version_id, status=DocumentStatus.SUPERSEDED.value)
            uow.documents.update_status(version_id, status=DocumentStatus.ACTIVE.value)
            uow.commit()
        return superseded

    @staticmethod
    def _now():
        from src.agent.contracts import utc_now
        return utc_now()
