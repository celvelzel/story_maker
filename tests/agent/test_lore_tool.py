from src.agent.tools.base import ToolContext
from src.agent.tools.lore_tools import SearchWorldLoreArgs, search_world_lore
from src.engine.world_state_service import WorldStateGateway
from src.retrieval.chunker import DeterministicChunker
from src.retrieval.embeddings import HashEmbedding
from src.retrieval.parser import DocumentParser
from src.retrieval.retriever import InMemoryVectorStore, LoreRetriever


def test_lore_tool_returns_only_retriever_context():
    parsed = DocumentParser().parse(world_id="s", document_id="d", version_id="v", filename="a.md", content=b"The moon gate opens at dawn.")
    retriever = LoreRetriever(InMemoryVectorStore(), HashEmbedding(8))
    retriever.index(DeterministicChunker().split(parsed))
    result = search_world_lore(SearchWorldLoreArgs(query="moon gate"), ToolContext("s", "r", WorldStateGateway(), metadata={"retriever": retriever, "world_id": "s"}))
    assert result.ok and result.data["citations"]
