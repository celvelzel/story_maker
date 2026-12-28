"""Transport-neutral failure of an application use case."""
from __future__ import annotations

from typing import Optional


class ApplicationError(Exception):
    """A business rule refused the request.

    ``code`` is the stable contract shared with clients.  The transport
    layer owns the mapping from code to status code and response envelope,
    so this error never carries HTTP details.
    """

    def __init__(self, code: str, message: str, *, trace_id: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.trace_id = trace_id


class TurnInProgress(ApplicationError):
    """The same turn request is already being processed.

    The caller must not start a second model call.  The run that holds
    the request is named, so the client can follow it instead.
    """

    def __init__(self, *, run_id: str, trace_id: Optional[str] = None):
        super().__init__(
            "turn_in_progress",
            "The request is already being processed",
            trace_id=trace_id,
        )
        self.run_id = run_id
