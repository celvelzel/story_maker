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
