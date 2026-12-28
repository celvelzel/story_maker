"""Finite, sequential Agent loop with explicit termination reasons."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Sequence
from uuid import uuid4

from .contracts import (
    AgentErrorObject,
    AgentRun,
    ModelResponse,
    RunState,
    TerminationReason,
    ToolCall,
    ToolResult,
    openai_tool_calls,
    utc_now,
)
from .errors import AgentError
from .model import AgentModel
from .policies import PolicyContext
from .tools.base import ToolContext
from .tools.registry import ToolRegistry


@dataclass
class ToolAttempt:
    """Audit metadata for one proposed call, identified by its runtime event."""

    call_id: str
    created_at: datetime
    name: str = "<unknown>"
    risk_level: str = "unknown"
    argument_names: tuple[str, ...] = ()
    outcome: dict[str, Any] | None = None

    def finish(self, *, ok: bool, elapsed_ms: float | None = None, error: AgentError | AgentErrorObject | None = None) -> None:
        summary: dict[str, Any] = {"ok": ok, "elapsed_ms": elapsed_ms}
        if error is not None:
            summary["error"] = {"code": error.code, "stage": error.stage, "retryable": error.retryable}
        self.outcome = summary


def _token_count(response: ModelResponse, field: str) -> int | str:
    """Return the token count of one model call.

    A provider that does not report its usage says so with ``absent``.
    Reporting zero would claim that the call was free.
    """
    value = getattr(response.usage, field, None)
    if value is None:
        return "absent"
    return int(value)


@dataclass
class RuntimeResult:
    run: AgentRun
    text: str | None = None
    tool_results: List[ToolResult] = field(default_factory=list)
    confirmation: Dict[str, Any] | None = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    tool_attempts: List[ToolAttempt] = field(default_factory=list)


class AgentRuntime:
    def __init__(
        self,
        model: AgentModel,
        registry: ToolRegistry,
        *,
        max_steps: int = 4,
        max_tool_calls: int | None = None,
        read_tool_budget: int | None = None,
        write_tool_budget: int | None = None,
        total_timeout_seconds: float = 30.0,
        policy: PolicyContext | None = None,
        system_prompt: str | None = None,
        prompt_version: str | None = None,
    ):
        self.model = model
        self.registry = registry
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls if max_tool_calls is not None else max_steps
        # The tool budget is not one pool any more.  A read answers a
        # question and a write proposes a change to the world, so they
        # are counted against quotas of their own: a deployment may
        # give the cheap tool plenty of room and the costly one very
        # little.  The defaults are the behaviour that always was.
        self.read_tool_budget = read_tool_budget if read_tool_budget is not None else self.max_tool_calls
        self.write_tool_budget = write_tool_budget if write_tool_budget is not None else 1
        self.total_timeout_seconds = total_timeout_seconds
        self.policy = policy or PolicyContext()
        self.system_prompt = system_prompt
        self.prompt_version = prompt_version

    def run(self, *, session_id: str, user_input: str, tool_context: ToolContext, recent_messages: Sequence[Dict[str, Any]] = ()) -> RuntimeResult:
        run = AgentRun(run_id=tool_context.run_id or str(uuid4()), session_id=session_id, trace_id=tool_context.trace_id or str(uuid4()), max_steps=self.max_steps)
        run.prompt_version = self.prompt_version
        started = time.monotonic()
        messages: List[Dict[str, Any]] = []
        if self.system_prompt:
            # The prompt is a system turn of its own, ahead of the history.
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(recent_messages)
        messages.append({"role": "user", "content": user_input})
        outcome = RuntimeResult(run, events=[self._event(run, "run_started")])
        events = outcome.events
        tool_calls_used = 0
        # Read-only calls with the same arguments answer the same
        # question, so the second one is answered from the first one's
        # result.  A call that can change the world is never answered
        # from the cache, and it clears the cache.
        read_cache: Dict[str, ToolResult] = {}
        # The budget of each risk level is spent as the turn goes.  A
        # write is counted when it produces a proposal, because a write
        # that changed nothing costs the world nothing.
        read_budget_spent = 0
        write_budget_spent = 0
        for _ in range(self.max_steps):
            remaining = self.total_timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                run.state = RunState.FAILED
                run.termination_reason = TerminationReason.TOTAL_TIMEOUT
                events.append(self._event(run, "failed", reason=run.termination_reason.value))
                return outcome
            run.step_count += 1
            try:
                response = self._call_with_timeout(self.model.complete, (messages, self.registry.schemas()), {}, remaining)
                events.append(self._event(
                    run,
                    "stage",
                    stage="model_completed",
                    step=run.step_count,
                    input_tokens=_token_count(response, "input_tokens"),
                    output_tokens=_token_count(response, "output_tokens"),
                    latency_ms=round(response.latency_ms, 3),
                ))
            except FutureTimeoutError:
                return self._failed(outcome, TerminationReason.TOTAL_TIMEOUT, AgentError("total_timeout", "model_call", "Model call exceeded the run deadline"))
            except AgentError as exc:
                return self._failed(outcome, TerminationReason.MODEL_ERROR, exc)
            except Exception:
                return self._failed(outcome, TerminationReason.MODEL_ERROR, AgentError("model_error", "model_call", "Model request failed", retryable=True))
            if response.content and not response.tool_calls:
                run.state = RunState.COMPLETED
                run.termination_reason = TerminationReason.FINAL_ANSWER
                events.append(self._event(run, "completed", reason=run.termination_reason.value))
                outcome.text = response.content
                return outcome
            if not response.tool_calls:
                return self._failed(outcome, TerminationReason.MODEL_ERROR, AgentError("missing_final_text", "model_call", "Model returned neither text nor tools"))
            # The provider only accepts a tool result when it can see the
            # assistant turn that asked for the call.  The turn is added
            # before the first tool runs, and it carries every call the
            # model proposed.
            messages.append({
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": openai_tool_calls(response.tool_calls),
            })
            for model_call in response.tool_calls:
                if tool_calls_used >= self.max_tool_calls:
                    return self._failed(outcome, TerminationReason.MAX_STEPS, AgentError(
                        "max_steps",
                        "runtime",
                        f"Maximum Agent tool calls exceeded: {tool_calls_used}/{self.max_tool_calls}",
                        details={"tool_calls_used": tool_calls_used, "max_tool_calls": self.max_tool_calls, "max_steps": self.max_steps},
                    ))
                tool_calls_used += 1
                proposed = self._event(run, "tool_proposed", tool=model_call.name, tool_call_id=model_call.id)
                events.append(proposed)
                attempt = ToolAttempt(proposed["event_id"], datetime.fromisoformat(proposed["created_at"]))
                outcome.tool_attempts.append(attempt)
                try:
                    definition = self.registry.get(model_call.name)
                    attempt.name = definition.name
                    attempt.risk_level = definition.risk_level
                    is_write = definition.risk_level == "write"
                    budget = self.write_tool_budget if is_write else self.read_tool_budget
                    spent = write_budget_spent if is_write else read_budget_spent
                    if spent >= budget:
                        # The quota of this risk level is used up.  The
                        # turn ends with a reason of its own, so the
                        # caller can tell it apart from a turn that ran
                        # out of steps.
                        return self._failed(outcome, TerminationReason.TOOL_BUDGET_EXHAUSTED, AgentError(
                            "tool_budget_exhausted",
                            "runtime",
                            f"{definition.risk_level} tool budget exhausted: {spent}/{budget}",
                            details={
                                "tool": definition.name,
                                "tool_call_id": model_call.id,
                                "risk_level": definition.risk_level,
                                "budget": budget,
                                "spent": spent,
                                "read_tool_budget": self.read_tool_budget,
                                "write_tool_budget": self.write_tool_budget,
                            },
                        ), attempt=attempt)
                    if not is_write:
                        read_budget_spent += 1
                    arguments = json.loads(model_call.arguments_raw or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("tool arguments must be an object")
                    call = ToolCall(id=model_call.id, name=model_call.name, arguments=arguments, risk_level=definition.risk_level, retryable=definition.retryable, timeout_seconds=definition.timeout_seconds)
                    attempt.argument_names = tuple(sorted(definition.input_model.model_fields.keys() & arguments.keys()))
                    cache_key = None
                    if definition.risk_level == "read":
                        cache_key = f"{definition.name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"
                        cached = read_cache.get(cache_key)
                        if cached is not None:
                            result = cached.model_copy(update={"tool_call_id": call.id, "elapsed_ms": 0.0})
                            outcome.tool_results.append(result)
                            attempt.finish(ok=result.ok, elapsed_ms=0.0, error=result.error)
                            attempt.outcome["cached"] = True
                            events.append(self._event(run, "tool_result", tool=call.name, tool_call_id=call.id, ok=result.ok, elapsed_ms=0.0, cached=True))
                            messages.append({"role": "tool", "tool_call_id": call.id, "content": result.model_dump_json()})
                            continue
                    remaining = self.total_timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        return self._failed(outcome, TerminationReason.TOTAL_TIMEOUT, AgentError("total_timeout", "tool_execute", "Run deadline exceeded before tool execution"), attempt=attempt)
                    timeout = min(definition.timeout_seconds, remaining)
                    result = self._call_with_timeout(self.registry.execute, (call, tool_context, self.policy), {}, timeout)
                    outcome.tool_results.append(result)
                    attempt.finish(ok=result.ok, elapsed_ms=result.elapsed_ms, error=result.error)
                    events.append(self._event(run, "tool_result", tool=call.name, tool_call_id=call.id, ok=result.ok, elapsed_ms=result.elapsed_ms))
                    if cache_key is not None:
                        read_cache[cache_key] = result
                    else:
                        # A write may have changed what a read would
                        # return, so the cached reads are no longer
                        # answers to the same question.
                        read_cache.clear()
                    if definition.requires_confirmation and result.ok:
                        write_budget_spent += 1
                        run.state = RunState.AWAITING_CONFIRMATION
                        events.append(self._event(run, "confirmation_required", confirmation_id=result.data.get("proposal", {}).get("confirmation_id")))
                        outcome.confirmation = result.data.get("proposal")
                        return outcome
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result.model_dump_json(),
                    })
                except json.JSONDecodeError:
                    return self._failed(outcome, TerminationReason.INVALID_ARGUMENTS, AgentError("invalid_arguments", "tool_validation", "Tool arguments are not valid JSON"), attempt=attempt)
                except FutureTimeoutError:
                    return self._failed(outcome, TerminationReason.TOOL_TIMEOUT, AgentError("tool_timeout", "tool_execute", "Tool exceeded its declared timeout", retryable=False), attempt=attempt)
                except AgentError as exc:
                    reason = {
                        "unknown_tool": TerminationReason.UNKNOWN_TOOL,
                        "invalid_arguments": TerminationReason.INVALID_ARGUMENTS,
                        "permission_denied": TerminationReason.PERMISSION_DENIED,
                    }.get(exc.code, TerminationReason.TOOL_ERROR)
                    return self._failed(outcome, reason, exc, attempt=attempt)
                except Exception:
                    return self._failed(outcome, TerminationReason.TOOL_ERROR, AgentError("tool_error", "tool_execute", "Tool execution failed"), attempt=attempt)
        run.state = RunState.FAILED
        run.termination_reason = TerminationReason.MAX_STEPS
        run.error = AgentError(
            "max_steps",
            "runtime",
            f"Maximum Agent steps exceeded: {run.step_count}/{self.max_steps}",
            details={"steps": run.step_count, "max_steps": self.max_steps, "max_tool_calls": self.max_tool_calls},
        ).as_contract()
        events.append(self._event(run, "failed", reason=run.termination_reason.value))
        return outcome

    @staticmethod
    def _event(run: AgentRun, name: str, **payload: Any) -> Dict[str, Any]:
        return {
            "event_id": str(uuid4()),
            "event": name,
            "run_id": run.run_id,
            "trace_id": run.trace_id,
            "created_at": utc_now().isoformat(),
            "data": payload,
            **payload,
        }

    @staticmethod
    def _call_with_timeout(function: Any, args: tuple[Any, ...], kwargs: Dict[str, Any], timeout: float) -> Any:
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(function, *args, **kwargs)
        try:
            return future.result(timeout=max(0.001, timeout))
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _failed(outcome: RuntimeResult, reason: TerminationReason, error: AgentError, *, attempt: ToolAttempt | None = None) -> RuntimeResult:
        if attempt is not None and attempt.outcome is None:
            attempt.finish(ok=False, error=error)
        run = outcome.run
        run.state = RunState.FAILED
        run.termination_reason = reason
        run.error = error.as_contract()
        outcome.events.append(AgentRuntime._event(run, "failed", reason=reason.value, error=run.error.model_dump(mode="json")))
        return outcome
