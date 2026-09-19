"""Static lore retrieval with provenance and safety boundaries."""

from .chunker import DeterministicChunker
from .embeddings import HashEmbedding
from .models import Chunk, DocumentStatus, LoreCitation, RetrievalResult
from .retriever import InMemoryVectorStore, LoreRetriever

__all__ = ["Chunk", "DocumentStatus", "LoreCitation", "RetrievalResult", "DeterministicChunker", "HashEmbedding", "InMemoryVectorStore", "LoreRetriever"]
