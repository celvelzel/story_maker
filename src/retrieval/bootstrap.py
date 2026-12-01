"""Build the retrieval stack from the environment.

The vector store client and the collection it keeps belong to this
package, because this package is the one that speaks their language.  A
boundary that built its own client would speak the vendor's language too,
and the vendor's version of the world would spread.
"""
from __future__ import annotations

import os
from typing import Optional

from .embeddings import HashEmbedding
from .qdrant_store import QdrantVectorStore
from .retriever import LoreRetriever

#: The collection the lore of every world is stored in.
DEFAULT_COLLECTION = "storyweaver_lore"

#: The size of the vectors the offline embedding produces.  The collection
#: is created with the size of the embedding, so the two cannot drift.
EMBEDDING_DIMENSION = 32

#: How long the store is given to answer, in seconds.
CONNECTION_TIMEOUT_SECONDS = 5


def build_retriever_from_env() -> Optional[LoreRetriever]:
    """Return the retriever the environment asks for.

    ``None`` means the platform runs without a vector store, which is a
    supported state: the lore endpoints then report that retrieval is not
    configured instead of failing.
    """
    url = os.getenv("QDRANT_URL", "").strip()
    if not url:
        return None
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        embedding = HashEmbedding(EMBEDDING_DIMENSION)
        collection = os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)
        client = QdrantClient(url=url, timeout=CONNECTION_TIMEOUT_SECONDS)
        try:
            client.get_collection(collection)
        except Exception:
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=embedding.dimension, distance=Distance.COSINE),
            )
        return LoreRetriever(QdrantVectorStore(client, collection), embedding)
    except Exception:
        return None

