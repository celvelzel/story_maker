"""Tool declarations; all arguments are validated before execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol, Type

from pydantic import BaseModel

from ..contracts import ToolResult
from src.engine.world_state_service import WorldStateGateway


class LoreEvidence(Protocol):
    """The read-only result of a lore search."""

    def model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        """Return the evidence as a serializable payload."""


class LoreSearch(Protocol):
    """The lore source a tool may query.

    The agent declares the capability it needs instead of importing the
    retrieval package, so the two packages keep one direction.
    """

    def search(self, query: str, *, world_id: str, top_k: int = 5) -> LoreEvidence:
        """Return the evidence of one query inside one world."""


@dataclass
class ToolContext:
    session_id: str
    run_id: str
    world: WorldStateGateway
    trace_id: str = ""
    world_id: str = ""
    retriever: Optional[LoreSearch] = None

    @property
    def scope(self) -> str:
        """The world a read-only tool may see."""
        return self.world_id or self.session_id


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_model: Type[BaseModel]
    handler: Callable[[BaseModel, ToolContext], ToolResult]
    risk_level: str = "read"
    requires_confirmation: bool = False
    retryable: bool = False
    timeout_seconds: float = 10.0

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }
