"""The Agent's consistency check is local; the story pipeline may ask a model.

The Agent tool has its own timeout and its own budget, and it belongs to
a runtime whose model is configured one way.  A hidden call to another
provider inside that tool would answer a different question than the one
the client asked, at a cost and a latency nobody agreed to.  So the
Agent's check runs the deterministic layers only, and the story pipeline
keeps its model-assisted arbitration.
"""
from unittest.mock import patch

from src.engine.world_state_service import WorldStateGateway
from src.knowledge_graph.conflict_detector import ConflictDetector
from src.knowledge_graph.graph import KnowledgeGraph


def test_the_world_check_sends_no_request_to_a_provider():
    world = WorldStateGateway()
    with patch("src.utils.api_client.llm_client.chat_json") as chat:
        result = world.check_consistency("The keeper walks into the hall.")
    assert chat.called is False
    assert result["checked_layers"] == ["rule", "temporal"]
    assert result["count"] == 0


def test_the_world_check_still_finds_a_rule_conflict():
    kg = KnowledgeGraph()
    kg.add_entity("Ada", "person")
    kg.add_entity("Gate", "location")
    # "ally_of" and "enemy_of" are an exclusive pair: the same pair of
    # entities cannot hold both at once.
    kg.add_relation("Ada", "Gate", "ally_of")
    kg.add_relation("Ada", "Gate", "enemy_of")
    world = WorldStateGateway(kg)
    result = world.check_consistency("Ada stands at the gate.")
    assert result["count"] >= 1
    assert result["conflicts"][0]["type"] == "exclusive_relation"
    assert result["checked_layers"] == ["rule", "temporal"]


def test_the_story_pipeline_still_asks_the_model():
    """The legacy path keeps its model-assisted layer."""
    kg = KnowledgeGraph()
    kg.add_entity("Ada", "person")
    detector = ConflictDetector(kg)
    with patch.object(ConflictDetector, "_llm_check", return_value=[]) as llm:
        detector.check_all("Ada walks.")
    assert llm.called is True


def test_the_story_pipeline_can_be_asked_not_to_ask_the_model():
    kg = KnowledgeGraph()
    kg.add_entity("Ada", "person")
    detector = ConflictDetector(kg)
    with patch.object(ConflictDetector, "_llm_check", return_value=[]) as llm:
        detector.check_all("Ada walks.", include_llm=False)
    assert llm.called is False
