"""Conversion between the persisted world snapshot and the engine gateway."""
from __future__ import annotations

from src.agent.contracts import utc_now
from src.engine.world_state_service import WorldStateGateway
from src.persistence.ports import WorldStateRecord


def world_from_record(record: WorldStateRecord) -> WorldStateGateway:
    """Rebuild the world gateway from a persisted snapshot."""
    return WorldStateGateway.from_snapshot(record.snapshot, version=record.version)


def record_from_world(session_id: str, world: WorldStateGateway) -> WorldStateRecord:
    """Project the world gateway into a persistable record."""
    return WorldStateRecord(
        session_id=session_id,
        version=world.version,
        snapshot=world.snapshot(),
        updated_at=utc_now(),
    )
