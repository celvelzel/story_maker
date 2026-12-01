"""Static lore retrieval with provenance and safety boundaries."""

from .bootstrap import build_retriever_from_env
from .chunker import DeterministicChunker
from .embeddings import HashEmbedding
from .models import Chunk, DocumentStatus, LoreCitation, RetrievalResult
from .retriever import InMemoryVectorStore, LoreRetriever
from .reranker import LexicalOverlapReranker, Reranker
from .ingestion import IngestionOutcome, LoreIngestionService

__all__ = ["Chunk", "DocumentStatus", "LoreCitation", "RetrievalResult", "DeterministicChunker", "HashEmbedding", "InMemoryVectorStore", "LoreRetriever", "LexicalOverlapReranker", "Reranker", "IngestionOutcome", "LoreIngestionService", "build_retriever_from_env"]
