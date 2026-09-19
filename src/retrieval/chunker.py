"""Deterministic paragraph/character chunking with a configuration fingerprint."""
from __future__ import annotations

import hashlib
import json
import re
from typing import List

from .models import Chunk, ParsedDocument


class DeterministicChunker:
    def __init__(self, *, max_chars: int = 800, overlap_chars: int = 120, embedding_model: str = "hash", embedding_version: str = "1"):
        if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap must be non-negative and smaller than max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.embedding_model = embedding_model
        self.embedding_version = embedding_version
        self.config_fingerprint = hashlib.sha256(json.dumps({"max_chars": max_chars, "overlap_chars": overlap_chars, "embedding_model": embedding_model, "embedding_version": embedding_version}, sort_keys=True).encode()).hexdigest()[:16]

    def split(self, document: ParsedDocument) -> List[Chunk]:
        sections = re.split(r"\n(?=#+\s)", document.text)
        chunks: List[Chunk] = []
        ordinal = 0
        for section_text in sections:
            section_text = section_text.strip()
            if not section_text:
                continue
            heading = section_text.splitlines()[0] if section_text.startswith("#") else None
            start = 0
            while start < len(section_text):
                end = min(len(section_text), start + self.max_chars)
                text = section_text[start:end].strip()
                if text:
                    digest = hashlib.sha256(f"{document.version_id}:{ordinal}:{text}".encode("utf-8")).hexdigest()[:20]
                    chunks.append(Chunk(
                        world_id=document.world_id, document_id=document.document_id, version_id=document.version_id,
                        chunk_id=digest, ordinal=ordinal, filename=document.filename, media_type=document.media_type,
                        section=heading, page=None, text=text, checksum=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        embedding_model=self.embedding_model, embedding_version=self.embedding_version,
                        embedding_dimension=0, config_fingerprint=self.config_fingerprint,
                    ))
                    ordinal += 1
                if end >= len(section_text):
                    break
                start = max(0, end - self.overlap_chars)
        return chunks
