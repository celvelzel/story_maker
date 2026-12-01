from src.persistence.repositories import InMemoryUnitOfWork, InMemoryState
from src.retrieval.chunker import DeterministicChunker
from src.retrieval.embeddings import HashEmbedding
from src.retrieval.ingestion import LoreIngestionService
from src.retrieval.models import DocumentStatus
from src.retrieval.retriever import InMemoryVectorStore, LoreRetriever


def _service():
    store = InMemoryVectorStore()
    retriever = LoreRetriever(store, HashEmbedding(16))
    state = InMemoryState()
    service = LoreIngestionService(retriever, lambda: InMemoryUnitOfWork(state), chunker=DeterministicChunker(max_chars=200))
    return service, retriever, state


def test_ingestion_is_versioned_idempotent_and_supersedes_old_chunks():
    service, retriever, state = _service()
    first = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=b"# Old\nThe amber tower stands in the east.")
    assert first.status == DocumentStatus.ACTIVE
    assert service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=b"# Old\nThe amber tower stands in the east.").already_indexed

    second = service.ingest(world_id="world-a", document_id="lore", filename="lore.md", content=b"# New\nThe glass tower stands in the west.")
    assert second.status == DocumentStatus.ACTIVE and second.version_id != first.version_id
    records = InMemoryUnitOfWork(state).documents.list("world-a")
    assert {record.status for record in records} == {DocumentStatus.ACTIVE.value, DocumentStatus.SUPERSEDED.value}
    result = retriever.search("amber tower east", world_id="world-a")
    assert all(item.chunk.version_id != first.version_id for item in result.results)


def test_ingestion_marks_parse_failure_without_active_version():
    service, _, state = _service()
    result = service.ingest(world_id="world-a", document_id="bad", filename="bad.txt", content=b"")
    assert result.status == DocumentStatus.FAILED
    records = InMemoryUnitOfWork(state).documents.list("world-a")
    assert records[0].status == DocumentStatus.FAILED.value
