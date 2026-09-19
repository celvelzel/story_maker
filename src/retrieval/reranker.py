"""Optional deterministic reranking interfaces."""
from __future__ import annotations

import re
from typing import Protocol, Sequence


class Reranker(Protocol):
    def rerank(self, query: str, texts: Sequence[str]) -> Sequence[float]: ...


class LexicalOverlapReranker:
    """Small offline reranker used for tests and CPU-only demos."""

    def rerank(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        query_terms = set(re.findall(r"\w+", query.lower()))
        if not query_terms:
            return [0.0 for _ in texts]
        scores = []
        for text in texts:
            terms = set(re.findall(r"\w+", text.lower()))
            scores.append(len(query_terms & terms) / len(query_terms))
        return scores
