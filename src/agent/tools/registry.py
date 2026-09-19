"""Deterministic registry: lookup -> parse -> policy -> execute."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, Iterable

from pydantic import ValidationError

from ..contracts import ToolCall, ToolResult
from ..errors import AgentError, InvalidToolArgumentsError, UnknownToolError
from ..policies import PolicyContext, check_policy
from .base import ToolContext, ToolDefinition


class ToolRegistry:
    def __init__(self, definitions: Iterable[ToolDefinition] = ()):
        self._definitions: Dict[str, ToolDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: ToolDefinition) -> None:
        if definition.name in self._definitions:
            raise ValueError(f"Duplicate tool name: {definition.name}")
        self._definitions[definition.name] = definition

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._definitions[name]
        except KeyError as exc:
            raise UnknownToolError(name) from exc

    def schemas(self) -> list[Dict[str, Any]]:
        return [self._definitions[name].schema() for name in sorted(self._definitions)]

    def execute(self, call: ToolCall, context: ToolContext, policy: PolicyContext | None = None) -> ToolResult:
        definition = self.get(call.name)
        effective_policy = policy or PolicyContext()
        check_policy(
            risk_level=definition.risk_level,
            requires_confirmation=definition.requires_confirmation,
            context=effective_policy,
        )
        if call.risk_level != definition.risk_level or call.retryable != definition.retryable:
            raise AgentError("tool_declaration_mismatch", "tool_policy", "Model cannot override tool policy")
        try:
            args = definition.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            raise InvalidToolArgumentsError("Tool arguments failed schema validation", {"fields": exc.errors()}) from exc
        started = time.perf_counter()
        result = definition.handler(args, context)
        if result.tool_call_id != call.id:
            result = result.model_copy(update={"tool_call_id": call.id})
        # Confirmation metadata is part of the result contract. Keep the
        # nested proposal bound to the actual model call instead of the
        # handler's placeholder ID.
        proposal = result.data.get("proposal") if isinstance(result.data, dict) else None
        if isinstance(proposal, dict) and proposal.get("tool_call_id") != call.id:
            result = result.model_copy(update={"data": {**result.data, "proposal": {**proposal, "tool_call_id": call.id}}})
        return result.model_copy(update={"elapsed_ms": (time.perf_counter() - started) * 1000})
