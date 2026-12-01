"""Which document versions a reader may see.

The document table is the source of truth for publication: a version becomes
visible only when it has been published, and the vector index is a
projection of it.  A version that failed, was interrupted or is still being
indexed never reaches a reader.
"""
from __future__ import annotations

from typing import Callable, List

from src.persistence.ports import UnitOfWork

from .models import DocumentStatus, LoreContext
from .retriever import LoreRetriever


class PublishedVersions:
    """Reads the published version ids of one world from the document table."""

    def __init__(self, uow_factory: Callable[[], UnitOfWork]):
        self.uow_factory = uow_factory

    def of_world(self, world_id: str) -> List[str]:
        """Return the ids of the versions a reader may see."""
        with self.uow_factory() as uow:
            return [
                record.version_id
                for record in uow.documents.list(world_id)
                if record.status == DocumentStatus.ACTIVE.value
            ]


class LoreSearchService:
    """Searches lore and returns only what has been published.

    The version filter is applied inside the vector store, so a superseded
    version cannot occupy the candidate slots of a published one.
    """

    def __init__(self, retriever: LoreRetriever, published_versions: PublishedVersions):
        self.retriever = retriever
        self.published_versions = published_versions

    def search(self, query: str, *, world_id: str, top_k: int = 5) -> LoreContext:
        version_ids = set(self.published_versions.of_world(world_id))
        return self.retriever.search(query, world_id=world_id, top_k=top_k, version_ids=version_ids)
