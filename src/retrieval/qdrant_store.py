"""Optional Qdrant adapter behind the same retrieval payload contract.

The store answers one question: which chunks of a world match a vector?
Which of them a reader may see is decided by the document table, so the
adapter takes the published version ids as a filter instead of trusting
the status stored in the payload.
"""
from __future__ import annotations

from typing import Any, List, Optional, Set, Tuple

from .models import Chunk


class QdrantVectorStore:
    def __init__(self, client: Any, collection_name: str = "storyweaver_lore"):
        self.client = client
        self.collection_name = collection_name

    @staticmethod
    def point_id(chunk: Chunk) -> str:
        """Return the deterministic point id of a chunk.

        Qdrant accepts an unsigned integer or a UUID as point id, so the
        digest of the chunk is folded into a UUID.  The value stays a pure
        function of world, version and chunk, which is what makes an upload
        idempotent.
        """
        import hashlib
        import uuid

        digest = hashlib.sha256(f"{chunk.world_id}:{chunk.version_id}:{chunk.chunk_id}".encode("utf-8")).hexdigest()
        return str(uuid.UUID(hex=digest[:32]))

    def upsert(self, chunk: Chunk, vector: List[float]) -> None:
        from qdrant_client.models import PointStruct
        self.client.upsert(collection_name=self.collection_name, points=[PointStruct(id=self.point_id(chunk), vector=vector, payload=chunk.model_dump(mode="json"))])

    def delete_version(self, version_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        self.client.delete(collection_name=self.collection_name, points_selector=Filter(must=[FieldCondition(key="version_id", match=MatchValue(value=version_id))]))

    def search(self, *, world_id: str, query_vector: List[float], limit: int, version_ids: Optional[Set[str]] = None) -> List[Tuple[Chunk, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        # The status filter keeps the historical payload readable; the
        # version filter is what actually decides visibility.
        conditions = [
            FieldCondition(key="world_id", match=MatchValue(value=world_id)),
            FieldCondition(key="status", match=MatchValue(value="active")),
        ]
        if version_ids is not None:
            if not version_ids:
                return []
            conditions.append(FieldCondition(key="version_id", match=MatchAny(any=sorted(version_ids))))
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=Filter(must=conditions),
            limit=limit,
        )
        return [(Chunk.model_validate(point.payload), float(point.score)) for point in response.points]
