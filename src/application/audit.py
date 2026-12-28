"""Map runtime attempt metadata to its private persistence contract."""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta

from src.agent.runtime import ToolAttempt
from src.persistence.ports import ToolCallRecord


MAX_ARGUMENT_BYTES = 16 * 1024


def audit_records(run_id: str, attempts: Iterable[ToolAttempt]) -> Iterator[ToolCallRecord]:
    """Yield the audit records of one run in the order the calls were proposed.

    The stored timeline is read back in ``created_at`` order, and two
    proposals made in the same turn can share one clock reading because
    the clock of the operating system is coarser than the loop that
    proposes them.  A repeat would leave the order to an arbitrary
    tie-break, so the recorded time moves forward by a microsecond
    whenever it would otherwise repeat.  The audit order therefore
    stays the proposal order on every backend.
    """
    previous: datetime | None = None
    for attempt in attempts:
        created_at = attempt.created_at
        if previous is not None and created_at <= previous:
            created_at = previous + timedelta(microseconds=1)
        previous = created_at
        names: list[str] = []
        arguments = {"names": names, "truncated": False}
        # Match SQLAlchemy's default JSON encoding, including escaped Unicode.
        size = len(json.dumps(arguments))
        for name in attempt.argument_names:
            size += len(json.dumps(name)) + (2 if names else 0)
            if size > MAX_ARGUMENT_BYTES:
                arguments["truncated"] = True
                break
            names.append(name)
        yield ToolCallRecord(
            run_id=run_id,
            call_id=attempt.call_id,
            name=attempt.name,
            risk_level=attempt.risk_level,
            arguments=arguments,
            result=attempt.outcome,
            created_at=created_at,
        )
