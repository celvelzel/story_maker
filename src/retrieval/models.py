"""RAG domain models with stable provenance fields."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class DocumentStatus(StrEnum):
    PENDING = "pending"
    INDEXING = "indexing"
    ACTIVE = "active"
    FAILED = "failed"
    SUPERSEDED = "superseded"


class ParsedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")
    world_id: str
    document_id: str
    version_id: str
    filename: str
    media_type: str
    text: str
    checksum: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    world_id: str
    document_id: str
    version_id: str
    chunk_id: str
    ordinal: int = Field(ge=0)
    filename: str
    media_type: str
    section: Optional[str] = None
    page: Optional[int] = None
    text: str = Field(min_length=1)
    checksum: str
    embedding_model: str
    embedding_version: str
    # 0 is allowed before the embedding adapter fills the dimension during indexing.
    embedding_dimension: int = Field(ge=0)
    config_fingerprint: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: DocumentStatus = DocumentStatus.ACTIVE


class LoreCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    document_id: str
    version_id: str
    filename: str
    section: Optional[str] = None
    page: Optional[int] = None
    score: float


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk: Chunk
    vector_score: float
    rerank_score: Optional[float] = None


class LoreContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    results: List[RetrievalResult] = Field(default_factory=list)
    citations: List[LoreCitation] = Field(default_factory=list)
    insufficient_evidence: bool = False
    warnings: List[str] = Field(default_factory=list)
