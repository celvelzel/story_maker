"""Schema fingerprint of a live database.

The fingerprint is the shape an operator can compare against the expected
shape, so a drifted database becomes visible without reading the whole
schema by hand.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable

from sqlalchemy import inspect
from sqlalchemy.engine import Engine


def schema_fingerprint(
    engine: Engine,
    *,
    ignore_tables: Iterable[str] = ("alembic_version",),
) -> Dict[str, Any]:
    """Return the columns, indexes and unique constraints of every table.

    Types are reported as the backend reports them, so two fingerprints are
    only comparable when they come from the same backend.
    """
    ignored = set(ignore_tables)
    inspector = inspect(engine)
    fingerprint: Dict[str, Any] = {}
    for table in sorted(inspector.get_table_names()):
        if table in ignored:
            continue
        columns = sorted(
            (column["name"], str(column["type"]), bool(column["nullable"]))
            for column in inspector.get_columns(table)
        )
        indexes = sorted(
            (index["name"] or "", tuple(index["column_names"] or ()), bool(index.get("unique")))
            for index in inspector.get_indexes(table)
        )
        unique_constraints = sorted(
            (constraint["name"] or "", tuple(constraint["column_names"] or ()))
            for constraint in inspector.get_unique_constraints(table)
        )
        fingerprint[table] = {
            "columns": columns,
            "indexes": indexes,
            "unique_constraints": unique_constraints,
        }
    return fingerprint
