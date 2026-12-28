"""Injectable model adapter for OpenAI-compatible chat completions."""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence

from .contracts import ModelResponse, ModelToolCall, Usage
from .errors import AgentError


class AgentModel(Protocol):
    def complete(self, messages: Sequence[Dict[str, Any]], tools: Sequence[Dict[str, Any]] = ()) -> ModelResponse: ...


class FakeAgentModel:
    """Queue-based model for deterministic offline tests and scenario evaluation."""

    def __init__(self, responses: Iterable[ModelResponse | Exception]):
        self._responses = list(responses)
        self.calls: list[tuple[Sequence[Dict[str, Any]], Sequence[Dict[str, Any]]]] = []

    def complete(self, messages: Sequence[Dict[str, Any]], tools: Sequence[Dict[str, Any]] = ()) -> ModelResponse:
        self.calls.append((messages, tools))
        if not self._responses:
            raise AgentError("model_error", "model_call", "Fake model response queue is empty")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class OpenAICompatibleModel:
    """Thin adapter; it never owns the Agent loop or application state."""

    def __init__(self, client: Any, *, model: str, timeout_seconds: float = 60.0):
        self.client = client
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.supports_tools: Optional[bool] = None

    def complete(self, messages: Sequence[Dict[str, Any]], tools: Sequence[Dict[str, Any]] = ()) -> ModelResponse:
        started = time.perf_counter()
        payload: Dict[str, Any] = {"model": self.model, "messages": list(messages)}
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        try:
            response = self.client.chat.completions.create(**payload, timeout=self.timeout_seconds)
        except TypeError:
            # Some compatible clients do not accept timeout as a request kwarg.
            try:
                response = self.client.chat.completions.create(**payload)
            except Exception as exc:
                raise AgentError("model_error", "model_call", "Model request failed", retryable=True) from exc
        except Exception as exc:
            raise AgentError("model_error", "model_call", "Model request failed", retryable=True) from exc

        choice = response.choices[0]
        message = choice.message
        calls = []
        for call in getattr(message, "tool_calls", None) or []:
            function = getattr(call, "function", call)
            raw = getattr(function, "arguments", "{}") or "{}"
            if not isinstance(raw, str):
                raw = json.dumps(raw, ensure_ascii=False)
            calls.append(ModelToolCall(id=str(getattr(call, "id", "tool-call")), name=str(function.name), arguments_raw=raw))
        usage = getattr(response, "usage", None)
        normalized_usage = Usage(
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )
        self.supports_tools = self.supports_tools if not tools else True
        return ModelResponse(
            content=getattr(message, "content", None),
            tool_calls=calls,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=normalized_usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            supports_tools=self.supports_tools,
        )
