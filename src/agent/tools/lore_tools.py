"""Read-only lore search tool; world/session scope comes from ToolContext."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.agent.contracts import AgentErrorObject, ToolResult
from src.agent.tools.base import ToolContext, ToolDefinition


class SearchWorldLoreArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=20)


def search_world_lore(args: SearchWorldLoreArgs, context: ToolContext) -> ToolResult:
    if context.retriever is None:
        return ToolResult(tool_call_id="pending", name="search_world_lore", ok=False, error=AgentErrorObject(code="retrieval_unavailable", stage="tool_execute", message="Lore retriever is not configured", retryable=True))
    lore = context.retriever.search(args.query, world_id=(context.metadata or {}).get("world_id", context.session_id), top_k=args.top_k)
    return ToolResult(tool_call_id="pending", name="search_world_lore", ok=True, data=lore.model_dump(mode="json"))


def lore_tool() -> ToolDefinition:
    return ToolDefinition("search_world_lore", "Search read-only world setting references with citations.", SearchWorldLoreArgs, search_world_lore)
