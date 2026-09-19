"""Optional Qdrant adapter behind the same retrieval payload contract."""
from __future__ import annotations

from typing import Any, List, Tuple

from .models import Chunk


class QdrantVectorStore:
    def __init__(self, client: Any, collection_name: str = "storyweaver_lore"):
        self.client = client
        self.collection_name = collection_name

    @staticmethod
    def point_id(chunk: Chunk) -> str:
        import hashlib
        return hashlib.sha256(f"{chunk.world_id}:{chunk.version_id}:{chunk.chunk_id}".encode("utf-8")).hexdigest()

    def upsert(self, chunk: Chunk, vector: List[float]) -> None:
        from qdrant_client.models import PointStruct
        self.client.upsert(collection_name=self.collection_name, points=[PointStruct(id=self.point_id(chunk), vector=vector, payload=chunk.model_dump(mode="json"))])

    def delete_version(self, version_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        self.client.delete(collection_name=self.collection_name, points_selector=Filter(must=[FieldCondition(key="version_id", match=MatchValue(value=version_id))]))

    def search(self, *, world_id: str, query_vector: List[float], limit: int) -> List[Tuple[Chunk, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        hits = self.client.search(collection_name=self.collection_name, query_vector=query_vector, query_filter=Filter(must=[FieldCondition(key="world_id", match=MatchValue(value=world_id)), FieldCondition(key="status", match=MatchValue(value="active"))]), limit=limit)
        return [(Chunk.model_validate(hit.payload), float(hit.score)) for hit in hits]
