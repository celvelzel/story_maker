"""Tool policy evaluation independent from tool implementations."""
from __future__ import annotations

from dataclasses import dataclass

from .errors import AgentError


@dataclass(frozen=True)
class PolicyContext:
    permissions: frozenset[str] = frozenset({"read", "write"})
    confirmations_enabled: bool = True


def check_policy(*, risk_level: str, requires_confirmation: bool, context: PolicyContext) -> None:
    if risk_level not in context.permissions:
        raise AgentError("permission_denied", "tool_policy", f"Permission denied for risk level: {risk_level}")
    if requires_confirmation and not context.confirmations_enabled:
        raise AgentError("permission_denied", "tool_policy", "Write tools require confirmation")
