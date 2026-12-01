"""Describe a failure without repeating what the upstream said.

Every surface that reports a failure — a log line, an HTTP body, a
database record — follows the same rule: the kind of the failure, its
status and the size of the problem are reported; the content of the
prompt, of the answer and of the provider's response is not.

The rule exists because a provider error usually repeats the response
body of the provider, and that body may hold the prompt, the story the
user typed or a credential.
"""
from __future__ import annotations

from typing import Optional

__all__ = ["safe_reason"]


def safe_reason(exc: Optional[BaseException]) -> str:
    """Return a short description of a failure that carries no content.

    The type and, when the provider reported one, the status code are
    enough to locate the problem; the message of the exception is not,
    because it may quote the body of the response.
    """
    if exc is None:
        return "no error"
    status = getattr(exc, "status_code", None)
    if status:
        return f"{type(exc).__name__}(status={status})"
    return type(exc).__name__

