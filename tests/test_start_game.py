"""Start-game flow contract.

This file used to be a manual script: importing it created an engine, called
``start_game()`` and printed the result, so a pytest run silently exercised the
real model client and the real save directory. It is now a real test with a
mocked model client and a redirected save directory.
"""

from unittest.mock import patch

import pytest

from config import settings
from src.engine.game_engine import GameEngine, TurnResult


def _chat_json_router(messages, **kwargs):
    text = str(messages).lower()
    if "option" in text:
        return {
            "options": [
                {"text": "Explore the glade", "intent_hint": "explore", "risk_level": "low"},
            ]
        }
    return {"entities": [{"name": "Glade", "type": "location"}], "relations": []}


@pytest.fixture(autouse=True)
def _redirect_saves(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "KG_SAVE_DIR", tmp_path)


@patch("src.utils.api_client.llm_client")
def test_start_game_produces_story_options_and_graph(mock_llm):
    mock_llm.chat.return_value = "You stand at the edge of a dark forest."
    mock_llm.chat_json.side_effect = _chat_json_router

    # NLU is not part of the opening flow, and the default engine lifecycle
    # loads the optional models eagerly, which would reach the network.
    engine = GameEngine(genre="fantasy", auto_load_nlu=False)
    result = engine.start_game()

    assert isinstance(result, TurnResult)
    assert result.story_text
    assert result.options
    assert result.kg_html
