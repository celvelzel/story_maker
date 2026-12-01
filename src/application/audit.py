"""Map runtime attempt metadata to its private persistence contract."""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator

from src.agent.runtime import ToolAttempt
from src.persistence.ports import ToolCallRecord


MAX_ARGUMENT_BYTES = 16 * 1024


def audit_records(run_id: str, attempts: Iterable[ToolAttempt]) -> Iterator[ToolCallRecord]:
    for attempt in attempts:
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
            created_at=attempt.created_at,
        )
