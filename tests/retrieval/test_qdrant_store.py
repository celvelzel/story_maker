"""The Qdrant adapter against a real Qdrant server.

The fake stores cannot prove that the point ids, the client method and
the payload filter are accepted by a real server, so these cases run
against a disposable collection when ``TEST_QDRANT_URL`` is set.
"""
from __future__ import annotations

import uuid

import pytest

from src.retrieval.embeddings import HashEmbedding
from src.retrieval.models import Chunk, DocumentStatus
from src.retrieval.qdrant_store import QdrantVectorStore
from src.retrieval.retriever import LoreRetriever

pytest.importorskip("qdrant_client")


@pytest.fixture(scope="module")
def client_and_collection(qdrant_url):
    """Return the name of an empty collection that is removed afterwards."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    client = QdrantClient(url=qdrant_url, timeout=10)
    collection = "storyweaver_test_lore"
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=HashEmbedding().dimension, distance=Distance.COSINE),
    )
    yield client, collection
    if client.collection_exists(collection):
        client.delete_collection(collection)


@pytest.fixture
def client(client_and_collection):
    """Return a client on the shared collection."""
    client, _ = client_and_collection
    return client


@pytest.fixture
def collection(client_and_collection):
    """Return the name of the shared collection."""
    _, collection = client_and_collection
    return collection


@pytest.fixture
def chunk_factory():
    """Return a chunk factory whose ids belong to one test only.

    Every test owns its world and version, so the cases stay independent
    of the order in which they run.
    """
    counter = {"n": 0}

    def _make(text: str = "the lighthouse keeper watches the northern sea", *, world_id: str | None = None, version_id: str | None = None) -> Chunk:
        counter["n"] += 1
        world = world_id or f"world-{counter['n']}"
        version = version_id or f"version-{counter['n']}"
        return Chunk(
            world_id=world,
            document_id="lore",
            version_id=version,
            chunk_id=f"chunk-{counter['n']}",
            ordinal=0,
            filename="lore.md",
            media_type="text/markdown",
            text=text,
            checksum="c" * 64,
            embedding_model="hash",
            embedding_version="1",
            embedding_dimension=HashEmbedding().dimension,
            config_fingerprint="f" * 16,
            status=DocumentStatus.ACTIVE,
        )

    return _make


def test_the_point_id_is_accepted_by_the_server(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    chunk = chunk_factory()

    point_id = store.point_id(chunk)

    assert uuid.UUID(point_id)
    store.upsert(chunk, HashEmbedding().embed(chunk.text))
    stored = client.retrieve(collection_name=collection, ids=[point_id])
    assert [point.id for point in stored] == [point_id]


def test_the_point_id_is_stable_for_the_same_chunk(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    chunk = chunk_factory()

    assert store.point_id(chunk) == store.point_id(chunk)
    other = chunk.model_copy(update={"version_id": "another-version"})
    assert store.point_id(chunk) != store.point_id(other)


def test_a_search_returns_the_indexed_chunk(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    chunk = chunk_factory()
    store.upsert(chunk, embedding.embed(chunk.text))

    hits = store.search(world_id=chunk.world_id, query_vector=embedding.embed("lighthouse"), limit=5)

    assert [item[0].chunk_id for item in hits] == [chunk.chunk_id]
    assert hits[0][1] > 0


def test_a_search_is_limited_to_the_published_versions(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    chunk = chunk_factory()
    store.upsert(chunk, embedding.embed(chunk.text))

    hits = store.search(world_id=chunk.world_id, query_vector=embedding.embed("lighthouse"), limit=5, version_ids={chunk.version_id})

    assert [item[0].chunk_id for item in hits] == [chunk.chunk_id]


def test_a_superseded_version_is_not_returned(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    chunk = chunk_factory()
    store.upsert(chunk, embedding.embed(chunk.text))

    hits = store.search(world_id=chunk.world_id, query_vector=embedding.embed("lighthouse"), limit=5, version_ids={"a-different-version"})

    assert hits == []


def test_an_empty_version_filter_returns_nothing(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    chunk = chunk_factory()
    store.upsert(chunk, embedding.embed(chunk.text))

    hits = store.search(world_id=chunk.world_id, query_vector=embedding.embed("lighthouse"), limit=5, version_ids=set())

    assert hits == []


def test_a_search_does_not_cross_worlds(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    chunk = chunk_factory()
    store.upsert(chunk, embedding.embed(chunk.text))

    hits = store.search(world_id="another-world", query_vector=embedding.embed("lighthouse"), limit=5)

    assert hits == []


def test_a_version_can_be_deleted(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    chunk = chunk_factory()
    store.upsert(chunk, embedding.embed(chunk.text))

    store.delete_version(chunk.version_id)

    assert store.search(world_id=chunk.world_id, query_vector=embedding.embed("lighthouse"), limit=5) == []


def test_the_same_chunk_can_be_indexed_twice(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    chunk = chunk_factory()

    store.upsert(chunk, embedding.embed(chunk.text))
    store.upsert(chunk, embedding.embed(chunk.text))

    hits = store.search(world_id=chunk.world_id, query_vector=embedding.embed("lighthouse"), limit=5)
    assert [item[0].chunk_id for item in hits] == [chunk.chunk_id]


def test_the_retriever_reads_through_the_published_versions(client, collection, chunk_factory):
    store = QdrantVectorStore(client, collection)
    embedding = HashEmbedding()
    retriever = LoreRetriever(store, embedding)
    chunk = chunk_factory()
    retriever.index([chunk])

    context = retriever.search("lighthouse", world_id=chunk.world_id, top_k=5, version_ids={chunk.version_id})

    assert [citation.chunk_id for citation in context.citations] == [chunk.chunk_id]
