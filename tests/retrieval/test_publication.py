"""Only published document versions reach a reader."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from src.persistence.db import create_database_engine
from src.persistence.models import Base
from src.persistence.repositories import SqlAlchemyUnitOfWork, create_in_memory_uow_factory
from src.retrieval.chunker import DeterministicChunker
from src.retrieval.embeddings import HashEmbedding
from src.retrieval.ingestion import LoreIngestionService
from src.retrieval.models import DocumentStatus
from src.retrieval.publication import LoreSearchService, PublishedVersions
from src.retrieval.retriever import InMemoryVectorStore, LoreRetriever

AMBER = b"# Old\nThe amber tower stands in the east."
GLASS = b"# New\nThe glass tower stands in the west."


class _FailingPublishDocuments:
    """Fails when a version is published."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def update_status(self, version_id, *, status, error=None):
        if status == DocumentStatus.ACTIVE.value:
            raise RuntimeError("the publication failed")
        return self.inner.update_status(version_id, status=status, error=error)


class _FailingUnitOfWork:
    """A unit of work whose documents cannot publish a version."""

    def __init__(self, inner):
        self.inner = inner

    def __enter__(self):
        self.inner.__enter__()
        self.sessions = self.inner.sessions
        self.messages = self.inner.messages
        self.runs = self.inner.runs
        self.worlds = self.inner.worlds
        self.confirmations = self.inner.confirmations
        self.documents = _FailingPublishDocuments(self.inner.documents)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return self.inner.__exit__(exc_type, exc_value, traceback)

    def commit(self):
        return self.inner.commit()

    def rollback(self):
        return self.inner.rollback()


class _FailingCleanupRetriever:
    """Indexes like the real retriever but refuses to remove old vectors."""

    def __init__(self, inner):
        self.inner = inner

    def index(self, chunks):
        return self.inner.index(chunks)

    def remove_version(self, version_id: str) -> None:
        raise RuntimeError("the vector store refused the cleanup")


def _platform(uow_factory=None):
    """Return the ingestion service, the search service and the storage."""
    store = InMemoryVectorStore()
    retriever = LoreRetriever(store, HashEmbedding(16))
    if uow_factory is None:
        uow_factory = create_in_memory_uow_factory()
    chunker = DeterministicChunker(max_chars=200)
    service = LoreIngestionService(retriever, uow_factory, chunker=chunker)
    search = LoreSearchService(retriever, PublishedVersions(uow_factory))
    return service, search, uow_factory, retriever, chunker


def test_a_published_version_is_visible():
    service, search, _, _, _ = _platform()

    outcome = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=AMBER)

    assert outcome.status == DocumentStatus.ACTIVE
    context = search.search("amber tower", world_id="world-a")
    assert context.citations
    assert all(citation.version_id == outcome.version_id for citation in context.citations)


def test_another_world_sees_nothing():
    service, search, _, _, _ = _platform()
    service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=AMBER)

    assert search.search("amber tower", world_id="world-b").insufficient_evidence


def test_a_failed_replacement_keeps_the_old_version_visible():
    service, search, _, _, _ = _platform()
    first = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=AMBER)

    failed = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=b"")

    assert failed.status == DocumentStatus.FAILED
    context = search.search("amber tower", world_id="world-a")
    assert context.citations
    assert all(citation.version_id == first.version_id for citation in context.citations)


def test_a_version_that_cannot_be_published_stays_invisible():
    service, search, uow_factory, retriever, chunker = _platform()
    first = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=AMBER)
    failing = LoreIngestionService(
        retriever,
        lambda: _FailingUnitOfWork(uow_factory()),
        chunker=chunker,
    )

    outcome = failing.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=GLASS)

    assert outcome.status == DocumentStatus.FAILED
    assert not search.search("glass tower", world_id="world-a").citations
    context = search.search("amber tower", world_id="world-a")
    assert context.citations
    assert all(citation.version_id == first.version_id for citation in context.citations)


def test_a_failed_cleanup_leaves_the_old_version_invisible():
    service, search, uow_factory, retriever, chunker = _platform()
    first = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=AMBER)
    failing = LoreIngestionService(
        _FailingCleanupRetriever(retriever),
        uow_factory,
        chunker=chunker,
    )

    outcome = failing.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=GLASS)

    assert outcome.status == DocumentStatus.ACTIVE
    assert outcome.warnings
    stale = search.search("amber tower", world_id="world-a").citations
    assert all(citation.version_id != first.version_id for citation in stale)
    assert search.search("glass tower", world_id="world-a").citations
    assert first.version_id != outcome.version_id


def test_a_failed_upload_can_be_retried():
    service, _, _, _, _ = _platform()

    failed = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=b"")
    retried = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=b"")

    assert failed.status == DocumentStatus.FAILED
    assert retried.status == DocumentStatus.FAILED
    assert retried.version_id == failed.version_id


def test_the_same_content_is_ingested_once():
    service, _, _, _, _ = _platform()

    first = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=AMBER)
    again = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=AMBER)

    assert again.already_indexed
    assert again.version_id == first.version_id


@pytest.fixture(params=["memory", "sqlite"] + (["postgres"] if os.getenv("TEST_DATABASE_URL", "").strip() else []))
def publication_uow_factory(request, tmp_path):
    if request.param == "memory":
        yield create_in_memory_uow_factory()
    elif request.param == "postgres":
        engine = request.getfixturevalue("postgres_database")
        yield lambda: SqlAlchemyUnitOfWork(engine)
    else:
        engine = create_database_engine(f"sqlite:///{tmp_path / 'lore.db'}")
        Base.metadata.create_all(engine)
        try:
            yield lambda: SqlAlchemyUnitOfWork(engine)
        finally:
            engine.dispose()


def test_delayed_cleanup_cannot_delete_a_republished_document(publication_uow_factory, monkeypatch):
    service, search, _, retriever, _ = _platform(publication_uow_factory)

    def upload(content):
        return service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=content)

    first = upload(AMBER)
    cleanup_started = Event()
    resume_cleanup = Event()
    remove = retriever.remove_version

    def delayed_remove(version_id):
        if version_id == first.version_id:
            cleanup_started.set()
            assert resume_cleanup.wait(5)
        remove(version_id)

    monkeypatch.setattr(retriever, "remove_version", delayed_remove)
    with ThreadPoolExecutor(max_workers=1) as pool:
        replacement = pool.submit(upload, GLASS)
        try:
            assert cleanup_started.wait(5)
            republished = upload(AMBER)
        finally:
            resume_cleanup.set()
        assert replacement.result(timeout=5).warnings == []

    assert republished.status == DocumentStatus.ACTIVE
    assert republished.version_id != first.version_id
    context = search.search("amber tower", world_id="world-a")
    assert {citation.version_id for citation in context.citations} == {republished.version_id}
    assert upload(AMBER).already_indexed
    with publication_uow_factory() as uow:
        assert uow.documents.get(first.version_id).status == DocumentStatus.SUPERSEDED


def test_a_failed_overlapping_upload_cannot_unpublish_the_successful_one(publication_uow_factory, monkeypatch):
    service, search, _, _, _ = _platform(publication_uow_factory)
    parser_started = Event()
    resume_failure = Event()

    def parse_then_fail(**kwargs):
        parser_started.set()
        assert resume_failure.wait(5)
        raise ValueError("first upload failed")

    failing = LoreIngestionService(service.retriever, publication_uow_factory, chunker=service.chunker)
    monkeypatch.setattr(failing.parser, "parse", parse_then_fail)
    upload = {"world_id": "world-a", "document_id": "lore", "filename": "lore.md", "content": AMBER}
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(failing.ingest, **upload)
        try:
            assert parser_started.wait(5)
            successful = service.ingest(**upload)
        finally:
            resume_failure.set()
        failed = first.result(timeout=5)

    assert failed.status == DocumentStatus.FAILED
    assert successful.status == DocumentStatus.ACTIVE
    assert failed.version_id != successful.version_id
    context = search.search("amber tower", world_id="world-a")
    assert {citation.version_id for citation in context.citations} == {successful.version_id}
