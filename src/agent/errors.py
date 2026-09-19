"""Safe Agent exceptions; public errors never expose tracebacks."""
from __future__ import annotations

from typing import Any, Dict

from .contracts import AgentErrorObject


class AgentError(Exception):
    def __init__(self, code: str, stage: str, message: str, *, retryable: bool = False, details: Dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.message = message
        self.retryable = retryable
        self.details = details or {}

    def as_contract(self) -> AgentErrorObject:
        return AgentErrorObject(
            code=self.code,
            stage=self.stage,
            message=self.message,
            retryable=self.retryable,
            details=self.details,
        )


class UnknownToolError(AgentError):
    def __init__(self, name: str):
        super().__init__("unknown_tool", "tool_lookup", f"Unknown tool: {name}")


class InvalidToolArgumentsError(AgentError):
    def __init__(self, message: str, details: Dict[str, Any] | None = None):
        super().__init__("invalid_arguments", "tool_validation", message, details=details)
