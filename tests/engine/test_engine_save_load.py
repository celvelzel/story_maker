"""A save file states the strategies it was written with, and loading it
puts those strategies back in charge.
"""
from __future__ import annotations

import json

from src.engine.game_engine import GameEngine
from src.knowledge_graph.conflict_detector import KeepLatestResolver, LLMArbitrateResolver


def _engine(**kwargs) -> GameEngine:
    """Return an engine that does not load any model."""
    return GameEngine(genre="fantasy", auto_load_nlu=False, **kwargs)


def test_a_saved_game_keeps_its_strategies(tmp_path):
    path = tmp_path / "save.json"
    saved = _engine(conflict_resolution="keep_latest", extraction_mode="story_only", importance_mode="degree_only", summary_mode="flat")
    saved.kg.add_entity("Ada", "person", description="the hero")
    saved.save_game(str(path))

    restored = _engine(conflict_resolution="llm_arbitrate", extraction_mode="dual_extract", importance_mode="composite", summary_mode="layered")
    restored.load_game(str(path))

    assert restored.conflict_resolution == "keep_latest"
    assert restored.extraction_mode == "story_only"
    assert restored.importance_mode == "degree_only"
    assert restored.summary_mode == "flat"


def test_the_restored_conflict_resolver_is_the_one_of_the_save(tmp_path):
    path = tmp_path / "save.json"
    saved = _engine(conflict_resolution="keep_latest")
    saved.save_game(str(path))

    restored = _engine(conflict_resolution="llm_arbitrate")
    restored.load_game(str(path))

    assert isinstance(restored.conflict_resolver, KeepLatestResolver)
    assert not isinstance(restored.conflict_resolver, LLMArbitrateResolver)


def test_a_save_without_strategies_keeps_the_current_ones(tmp_path):
    path = tmp_path / "save.json"
    path.write_text(json.dumps({"state": {"turn_id": 3}, "kg": {}}), encoding="utf-8")

    restored = _engine(conflict_resolution="keep_latest", summary_mode="flat")
    restored.load_game(str(path))

    assert restored.conflict_resolution == "keep_latest"
    assert restored.summary_mode == "flat"
    assert isinstance(restored.conflict_resolver, KeepLatestResolver)


def test_the_world_survives_the_round_trip(tmp_path):
    path = tmp_path / "save.json"
    saved = _engine()
    saved.kg.add_entity("Ada", "person", description="the hero")
    saved.kg.add_relation("Ada", "Castle", "located_at", context="she lives there")
    saved.save_game(str(path))

    restored = _engine()
    restored.load_game(str(path))

    assert "Ada" in restored.kg.entity_names()
    assert restored.kg.num_edges == 1
    assert "Ada" in restored.kg_summary()


def test_the_engine_answers_the_questions_the_interface_asks():
    engine = _engine()
    engine.kg.add_entity("Ada", "person", description="the hero")
    # Both the interactive graph and the optional HTML fallback show edges.
    engine.kg.add_relation("Ada", "Castle", "located_at", context="she lives there")

    assert engine.kg_summary() == engine.kg.to_summary()
    assert "located_at" in engine.render_graph_html()
    assert engine.regenerate_options("") == []

