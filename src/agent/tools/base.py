"""Tool declarations; all arguments are validated before execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Type

from pydantic import BaseModel

from ..contracts import ToolResult
from src.engine.world_state_service import WorldStateGateway


@dataclass
class ToolContext:
    session_id: str
    run_id: str
    world: WorldStateGateway
    trace_id: str = ""
    metadata: Dict[str, Any] | None = None

    @property
    def retriever(self) -> Any:
        return (self.metadata or {}).get("retriever")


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
