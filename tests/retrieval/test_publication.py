"""Only published document versions reach a reader."""
from __future__ import annotations

from src.persistence.repositories import InMemoryState, InMemoryUnitOfWork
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


def _platform():
    """Return the ingestion service, the search service and the storage."""
    store = InMemoryVectorStore()
    retriever = LoreRetriever(store, HashEmbedding(16))
    state = InMemoryState()
    uow_factory = lambda: InMemoryUnitOfWork(state)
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
