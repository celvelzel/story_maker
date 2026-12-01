"""Integration tests: full engine pipeline with mocked LLM calls."""
import pytest
from unittest.mock import patch, MagicMock

from src.engine.game_engine import GameEngine, TurnResult
from src.engine.state import GameState
from src.knowledge_graph.graph import KnowledgeGraph
from src.nlg.option_generator import StoryOption


# ── Shared mock helpers ─────────────────────────────────────────────

def _mock_llm():
    """Return a mock that covers chat() and chat_json()."""
    m = MagicMock()
    m.chat.return_value = "The adventure continues in a moonlit glade."
    m.chat_json.side_effect = _chat_json_router
    return m


def _chat_json_router(messages, **kwargs):
    """Route chat_json calls based on prompt content."""
    text = str(messages)
    if "option" in text.lower():
        return {
            "options": [
                {"text": "Explore the glade", "intent_hint": "explore", "risk_level": "low"},
                {"text": "Set up camp", "intent_hint": "rest", "risk_level": "low"},
                {"text": "Call out into the darkness", "intent_hint": "dialogue", "risk_level": "medium"},
            ]
        }
    # relation extraction
    return {
        "entities": [{"name": "Glade", "type": "location"}],
        "relations": [],
    }


# ── GameState unit tests ────────────────────────────────────────────

class TestGameState:
    def test_add_narration(self):
        s = GameState()
        s.add_narration("Once upon a time.")
        assert len(s.story_history) == 1
        assert s.story_history[0]["role"] == "narrator"

    def test_add_player_input(self):
        s = GameState()
        s.add_player_input("go north")
        assert s.story_history[0]["role"] == "player"

    def test_recent_history_limit(self):
        s = GameState()
        for i in range(10):
            s.add_narration(f"Event {i}")
        # recent_history() returns a formatted string, not a list
        assert len(s.recent_history(3).split("\n")) == 3


# ── Engine: start_game ──────────────────────────────────────────────

class TestEngineStartGame:
    @patch("src.utils.api_client.llm_client")
    def test_start_game_returns_turn_result(self, mock_llm):
        mock_llm.chat.return_value = "You stand at the edge of a dark forest."
        mock_llm.chat_json.side_effect = _chat_json_router

        engine = GameEngine(genre="fantasy")
        result = engine.start_game()

        assert isinstance(result, TurnResult)
        assert len(result.story_text) > 0
        assert len(result.options) >= 1


# ── Engine: process_turn ────────────────────────────────────────────

class TestEngineProcessTurn:
    @patch("src.utils.api_client.llm_client")
    def test_process_turn_returns_turn_result(self, mock_llm):
        mock_llm.chat.return_value = "The moonlit path unfolds before you."
        mock_llm.chat_json.side_effect = _chat_json_router

        engine = GameEngine(genre="fantasy")
        # Seed state so process_turn has history
        engine.state.add_narration("You awaken in a glade.")

        result = engine.process_turn("look around")
        assert isinstance(result, TurnResult)
        assert "intent" in result.nlu_debug
        assert "intent_backend" in result.nlu_debug
        assert "intent_model_loaded" in result.nlu_debug

    @patch("src.utils.api_client.llm_client")
    def test_two_turns_accumulate_state(self, mock_llm):
        mock_llm.chat.return_value = "Story text."
        mock_llm.chat_json.side_effect = _chat_json_router

        engine = GameEngine()
        engine.state.add_narration("Opening.")

        engine.process_turn("action one")
        engine.process_turn("action two")

        # 1 opening + 2*(player+narration) = 5
        assert len(engine.state.story_history) == 5


# ── KG integration ──────────────────────────────────────────────────

class TestKGIntegration:
    def test_entities_added_across_turns(self):
        kg = KnowledgeGraph()
        kg.add_entity("Hero", "person")
        kg.add_entity("Forest", "location")
        kg.add_relation("Hero", "Forest", "entered")
        assert kg.graph.number_of_nodes() == 2
        assert kg.graph.number_of_edges() == 1

        kg.add_entity("Dragon", "creature")
        kg.add_relation("Hero", "Dragon", "encountered")
        assert kg.graph.number_of_nodes() == 3


class TestNLULifecycle:
    @patch("src.utils.api_client.llm_client")
    def test_engine_can_disable_nlu_autoload(self, mock_llm, tmp_path):
        mock_llm.chat.return_value = "Story text."
        mock_llm.chat_json.side_effect = _chat_json_router

        # Point at a checkpoint that is not there.  The engine loads the
        # intent classifier on the first turn when the auto-load is off, so
        # the outcome of this test must not depend on whether a trained
        # model happens to sit on the machine that runs it.
        engine = GameEngine(
            auto_load_nlu=False,
            intent_model_path=str(tmp_path / "no-trained-model"),
        )
        assert engine.nlu_status["intent_model_loaded"] is False

        engine.state.add_narration("Opening.")
        result = engine.process_turn("look around")
        assert result.nlu_debug["intent_model_loaded"] is False
        assert result.nlu_debug["intent_backend"] == "rule_fallback"

    @patch("src.utils.api_client.llm_client")
    def test_engine_records_loaded_intent_model_status(self, mock_llm, monkeypatch):
        mock_llm.chat.return_value = "Story text."
        mock_llm.chat_json.side_effect = _chat_json_router

        def _fake_load(self):
            self.model = object()
            self.tokenizer = object()
            self.backend = "distilbert"

        monkeypatch.setattr("src.nlu.intent_classifier.IntentClassifier.load", _fake_load)

        engine = GameEngine()
        assert engine.nlu_status["intent_model_loaded"] is True
        assert engine.nlu_status["intent_backend"] == "distilbert"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
