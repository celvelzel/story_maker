"""The write permission of the Agent and the vocabulary of the world are
two different things, and neither one silently changes the other.
"""
from __future__ import annotations

import pytest

from config import settings
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import (
    WRITABLE_ENTITY_TYPES,
    WRITABLE_RELATION_TYPES,
    default_world_tools,
)
from src.engine.world_state_service import WorldStateGateway
from src.knowledge_graph.graph import KnowledgeGraph


def _update(gateway: WorldStateGateway, arguments: dict):
    """Return the result of one update call."""
    from src.agent.contracts import ModelToolCall, ToolCall
    from src.agent.policies import PolicyContext

    registry = ToolRegistry(default_world_tools())
    call = ToolCall(id="call-1", name="update_world_state", arguments=arguments, risk_level="write", retryable=False)
    result = registry.execute(call, ToolContext("s", "r", gateway), PolicyContext())
    return result


def test_every_writable_type_belongs_to_the_vocabulary_of_the_world():
    assert WRITABLE_ENTITY_TYPES <= set(settings.KG_ENTITY_TYPES)
    assert WRITABLE_RELATION_TYPES <= set(settings.KG_RELATION_TYPES)


def test_a_new_type_of_the_world_does_not_grant_the_agent_the_right_to_write_it(monkeypatch):
    monkeypatch.setattr(settings, "KG_ENTITY_TYPES", list(settings.KG_ENTITY_TYPES) + ["artifact"])

    assert KnowledgeGraph.accepts_entity_type("artifact")
    assert "artifact" not in WRITABLE_ENTITY_TYPES

    gateway = WorldStateGateway()
    result = _update(gateway, {
        "operation": "upsert_entity", "name": "Crown", "entity_type": "artifact",
        "expected_world_version": 0, "idempotency_key": "idem-1",
    })

    assert not result.ok
    assert result.error.code == "invalid_arguments"
    assert "proposal" not in (result.data or {})
    assert gateway.entity_count == 0


def test_a_type_the_world_cannot_store_is_refused_instead_of_degraded(monkeypatch):
    monkeypatch.setattr(settings, "KG_ENTITY_TYPES", [item for item in settings.KG_ENTITY_TYPES if item != "creature"])
    gateway = WorldStateGateway()

    with pytest.raises(ValueError, match="unsupported entity type"):
        gateway.apply_operations(
            [{"operation": "upsert_entity", "name": "Wolf", "entity_type": "creature"}],
            expected_version=0,
        )

    assert gateway.entity_count == 0


def test_a_relation_the_world_cannot_store_is_refused():
    gateway = WorldStateGateway()

    with pytest.raises(ValueError, match="unsupported relation type"):
        gateway.apply_operations(
            [{"operation": "upsert_relation", "source": "Ada", "target": "Castle", "relation": "invented"}],
            expected_version=0,
        )

    assert gateway.relation_count == 0


def test_a_refused_write_leaves_the_world_untouched():
    gateway = WorldStateGateway()
    gateway.apply_operations([{"operation": "upsert_entity", "name": "Ada", "entity_type": "person"}], expected_version=0)
    before = gateway.snapshot()

    with pytest.raises(ValueError):
        gateway.apply_operations(
            [
                {"operation": "upsert_entity", "name": "Castle", "entity_type": "location"},
                {"operation": "upsert_relation", "source": "Ada", "target": "Castle", "relation": "invented"},
            ],
            expected_version=1,
        )

    assert gateway.snapshot() == before
    assert gateway.version == 1


def test_the_extractor_normalizes_into_the_vocabulary_of_the_world(monkeypatch):
    from src.knowledge_graph.relation_extractor import _normalize_type

    monkeypatch.setattr(settings, "KG_ENTITY_TYPES", list(settings.KG_ENTITY_TYPES) + ["artifact"])

    assert _normalize_type("npc") == "person"
    assert _normalize_type("artifact") == "artifact"
    assert _normalize_type("not a type") == "unknown"
