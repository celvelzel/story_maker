"""Deterministic offline embedding adapter used by unit tests and local demos."""
from __future__ import annotations

import hashlib
import math
from typing import Iterable, List


class HashEmbedding:
    model = "hash"
    version = "1"

    def __init__(self, dimension: int = 32):
        self.dimension = dimension

    def embed(self, text: str) -> List[float]:
        values = [0.0] * self.dimension
        for index, token in enumerate(text.lower().split()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            values[bucket] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def embed_many(self, texts: Iterable[str]) -> List[List[float]]:
        return [self.embed(text) for text in texts]
