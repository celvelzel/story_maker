"""Finite, sequential Agent loop with explicit termination reasons."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence
from uuid import uuid4

from .contracts import AgentRun, ModelResponse, RunState, TerminationReason, ToolCall, ToolResult
from .errors import AgentError
from .model import AgentModel
from .policies import PolicyContext
from .tools.base import ToolContext
from .tools.registry import ToolRegistry


@dataclass
class RuntimeResult:
    run: AgentRun
    text: str | None = None
    tool_results: List[ToolResult] = field(default_factory=list)
    confirmation: Dict[str, Any] | None = None


class AgentRuntime:
    def __init__(self, model: AgentModel, registry: ToolRegistry, *, max_steps: int = 4, total_timeout_seconds: float = 30.0, policy: PolicyContext | None = None):
        self.model = model
        self.registry = registry
        self.max_steps = max_steps
        self.total_timeout_seconds = total_timeout_seconds
        self.policy = policy or PolicyContext()

    def run(self, *, session_id: str, user_input: str, tool_context: ToolContext, recent_messages: Sequence[Dict[str, str]] = ()) -> RuntimeResult:
        run = AgentRun(run_id=tool_context.run_id or str(uuid4()), session_id=session_id, trace_id=tool_context.trace_id or str(uuid4()), max_steps=self.max_steps)
        started = time.monotonic()
        messages: List[Dict[str, str]] = list(recent_messages) + [{"role": "user", "content": user_input}]
        results: List[ToolResult] = []
        for _ in range(self.max_steps):
            if time.monotonic() - started > self.total_timeout_seconds:
                run.state = RunState.FAILED
                run.termination_reason = TerminationReason.TOTAL_TIMEOUT
                return RuntimeResult(run, tool_results=results)
            run.step_count += 1
            try:
                response = self.model.complete(messages, self.registry.schemas())
            except AgentError as exc:
                return self._failed(run, TerminationReason.MODEL_ERROR, exc, results)
            except Exception:
                return self._failed(run, TerminationReason.MODEL_ERROR, AgentError("model_error", "model_call", "Model request failed", retryable=True), results)
            if response.content and not response.tool_calls:
                run.state = RunState.COMPLETED
                run.termination_reason = TerminationReason.FINAL_ANSWER
                return RuntimeResult(run, text=response.content, tool_results=results)
            if not response.tool_calls:
                return self._failed(run, TerminationReason.MODEL_ERROR, AgentError("missing_final_text", "model_call", "Model returned neither text nor tools"), results)
            for model_call in response.tool_calls:
                try:
                    definition = self.registry.get(model_call.name)
                    arguments = json.loads(model_call.arguments_raw or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("tool arguments must be an object")
                    call = ToolCall(id=model_call.id, name=model_call.name, arguments=arguments, risk_level=definition.risk_level, retryable=definition.retryable, timeout_seconds=definition.timeout_seconds)
                    result = self.registry.execute(call, tool_context, self.policy)
                    results.append(result)
                    if definition.requires_confirmation and result.ok:
                        run.state = RunState.AWAITING_CONFIRMATION
                        return RuntimeResult(run, tool_results=results, confirmation=result.data.get("proposal"))
                    messages.append({"role": "tool", "content": result.model_dump_json()})
                except json.JSONDecodeError as exc:
                    return self._failed(run, TerminationReason.INVALID_ARGUMENTS, AgentError("invalid_arguments", "tool_validation", "Tool arguments are not valid JSON"), results)
                except AgentError as exc:
                    reason = {
                        "unknown_tool": TerminationReason.UNKNOWN_TOOL,
                        "invalid_arguments": TerminationReason.INVALID_ARGUMENTS,
                        "permission_denied": TerminationReason.PERMISSION_DENIED,
                    }.get(exc.code, TerminationReason.TOOL_ERROR)
                    return self._failed(run, reason, exc, results)
                except Exception:
                    return self._failed(run, TerminationReason.TOOL_ERROR, AgentError("tool_error", "tool_execute", "Tool execution failed"), results)
        run.state = RunState.FAILED
        run.termination_reason = TerminationReason.MAX_STEPS
        run.error = AgentError("max_steps", "runtime", "Maximum Agent steps exceeded").as_contract()
        return RuntimeResult(run, tool_results=results)

    @staticmethod
    def _failed(run: AgentRun, reason: TerminationReason, error: AgentError, results: List[ToolResult]) -> RuntimeResult:
        run.state = RunState.FAILED
        run.termination_reason = reason
        run.error = error.as_contract()
        return RuntimeResult(run, tool_results=results)
