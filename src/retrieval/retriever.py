"""World-isolated baseline retriever with structured insufficient evidence."""
from __future__ import annotations

import math
from threading import Lock
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .embeddings import HashEmbedding
from .models import Chunk, DocumentStatus, LoreCitation, LoreContext, RetrievalResult
from .safety import allow_in_context


class InMemoryVectorStore:
    def __init__(self):
        self._items: Dict[str, Tuple[Chunk, List[float]]] = {}
        self._lock = Lock()

    def upsert(self, chunk: Chunk, vector: List[float]) -> None:
        with self._lock:
            self._items[chunk.chunk_id] = (chunk, vector)

    def delete_version(self, version_id: str) -> None:
        with self._lock:
            self._items = {chunk_id: item for chunk_id, item in self._items.items() if item[0].version_id != version_id}

    def search(self, *, world_id: str, query_vector: List[float], limit: int, version_ids: Optional[Set[str]] = None) -> List[Tuple[Chunk, float]]:
        scored = []
        with self._lock:
            items = list(self._items.values())
        for chunk, vector in items:
            if chunk.world_id != world_id or chunk.status != DocumentStatus.ACTIVE:
                continue
            if version_ids is not None and chunk.version_id not in version_ids:
                continue
            score = sum(a * b for a, b in zip(query_vector, vector))
            scored.append((chunk, score))
        return sorted(scored, key=lambda item: (-item[1], item[0].ordinal))[:limit]


class LoreRetriever:
    def __init__(self, store: Any, embedding: HashEmbedding, *, min_score: float = 0.05, reranker: Any | None = None):
        self.store = store
        self.embedding = embedding
        self.min_score = min_score
        self.reranker = reranker

    def index(self, chunks: Iterable[Chunk]) -> int:
        count = 0
        for chunk in chunks:
            if chunk.embedding_dimension == 0:
                chunk = chunk.model_copy(update={"embedding_dimension": self.embedding.dimension})
            self.store.upsert(chunk, self.embedding.embed(chunk.text))
            count += 1
        return count

    def remove_version(self, version_id: str) -> None:
        delete = getattr(self.store, "delete_version", None)
        if delete is not None:
            delete(version_id)

    def search(self, query: str, *, world_id: str, top_k: int = 5, candidate_limit: int = 20, version_ids: Optional[Set[str]] = None) -> LoreContext:
        query = query.strip()
        if not query or len(query) > 2_000:
            raise ValueError("query must contain 1-2000 characters")
        top_k = max(1, min(top_k, 20))
        candidate_limit = max(top_k, min(candidate_limit, 100))
        if version_ids is not None and not version_ids:
            return LoreContext(query=query, results=[], citations=[], insufficient_evidence=True)
        query_vector = self.embedding.embed(query)
        if version_ids is None:
            hits = self.store.search(world_id=world_id, query_vector=query_vector, limit=candidate_limit)
        else:
            hits = self.store.search(world_id=world_id, query_vector=query_vector, limit=candidate_limit, version_ids=version_ids)
        raw = [(chunk, score) for chunk, score in hits if score >= self.min_score]
        candidates = raw[:candidate_limit]
        warnings = []
        if self.reranker is not None and candidates:
            try:
                values = list(self.reranker.rerank(query, [chunk.text for chunk, _ in candidates]))
                if len(values) != len(candidates):
                    raise ValueError("reranker returned an invalid score count")
                candidates = sorted(zip(candidates, values), key=lambda item: (-item[1], -item[0][1], item[0][0].ordinal))
                ranked = [(item[0][0], item[0][1], item[1]) for item in candidates[:top_k]]
            except Exception:
                warnings.append("reranker_failed_using_vector_order")
                ranked = [(chunk, score, None) for chunk, score in candidates[:top_k]]
        else:
            ranked = [(chunk, score, None) for chunk, score in candidates[:top_k]]
        results = [RetrievalResult(chunk=chunk, vector_score=score, rerank_score=rerank_score) for chunk, score, rerank_score in ranked]
        safe_results = []
        for result in results:
            allowed, flags = allow_in_context(result.chunk.text)
            if allowed:
                safe_results.append(result)
            else:
                warnings.append(f"chunk {result.chunk.chunk_id} blocked: {','.join(flags)}")
        citations = [LoreCitation(chunk_id=r.chunk.chunk_id, document_id=r.chunk.document_id, version_id=r.chunk.version_id, filename=r.chunk.filename, section=r.chunk.section, page=r.chunk.page, score=r.rerank_score if r.rerank_score is not None else r.vector_score) for r in safe_results]
        return LoreContext(query=query, results=safe_results, citations=citations, insufficient_evidence=not bool(safe_results), warnings=warnings)
