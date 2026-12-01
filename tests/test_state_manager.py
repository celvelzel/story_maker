"""Contract tests for the Streamlit session-state projection.

The runtime session files are read by the restore path and by the sidebar, so
the payload shape is a persisted contract. These tests pin that shape and the
isolation rules for the session defaults.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="the UI session-state module requires streamlit")

from src.engine.runtime_session import (
    RUNTIME_ENGINE_FILENAME,
    RUNTIME_SESSION_FILENAME,
    load_runtime_session,
)
from src.ui.state_manager import (
    initialize_state,
    persist_runtime_session,
    runtime_session_payload,
)

EXPECTED_PAYLOAD_KEYS = {
    "version",
    "genre",
    "history",
    "consistency_history",
    "kg_html",
    "options",
    "nlu_debug",
    "chat_fold_mode",
    "last_elapsed",
    "intent_model_path",
    "kg_conflict_resolution",
    "kg_extraction_mode",
    "kg_importance_mode",
    "kg_summary_mode",
    "eval_result",
    "eval_auto",
    "eval_llm",
    "eval_prev_auto",
    "eval_prev_llm",
    "eval_at",
    "engine_file",
}


class _FakeEngine:
    """Minimal stand-in for the game engine used by the persistence layer."""

    genre = "fantasy"

    def __init__(self) -> None:
        self.metadata_existed_during_save: bool | None = None

    def save_game(self, filepath: str) -> str:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_existed_during_save = (path.parent / RUNTIME_SESSION_FILENAME).exists()
        path.write_text('{"version": 1}', encoding="utf-8")
        return filepath


def _session_state(**overrides):
    state = {
        "engine": None,
        "history": [],
        "consistency_history": [],
        "kg_html": "",
        "options": [],
        "nlu_debug": {},
        "chat_fold_mode": False,
        "last_elapsed": 0.0,
        "intent_model_path": "",
        "kg_conflict_resolution": "llm_arbitrate",
        "kg_extraction_mode": "dual_extract",
        "kg_importance_mode": "composite",
        "kg_summary_mode": "layered",
        "eval_result": "",
        "eval_auto": {},
        "eval_llm": {},
        "eval_prev_auto": {},
        "eval_prev_llm": {},
        "eval_at": "",
    }
    state.update(overrides)
    return state


def test_initialize_state_gives_every_session_its_own_defaults():
    first: dict = {}
    second: dict = {}

    initialize_state(first)
    initialize_state(second)

    first["history"].append({"role": "user", "content": "hello"})
    first["eval_auto"]["distinct_1"] = 0.5

    assert second["history"] == []
    assert second["eval_auto"] == {}


def test_initialize_state_keeps_existing_values():
    state = {"history": [{"role": "assistant", "content": "Opening."}]}

    initialize_state(state)

    assert state["history"] == [{"role": "assistant", "content": "Opening."}]
    assert state["kg_html"] == ""


def test_runtime_session_payload_matches_the_persisted_protocol(tmp_path: Path):
    engine = _FakeEngine()
    state = _session_state(
        engine=engine,
        history=[{"role": "assistant", "content": "Opening."}],
        kg_html="<html></html>",
        eval_result="report",
        eval_at="2026-12-01 10:00:00",
    )

    payload = runtime_session_payload(engine, tmp_path / RUNTIME_ENGINE_FILENAME, state)

    assert set(payload) == EXPECTED_PAYLOAD_KEYS
    assert payload["version"] == 1
    assert payload["genre"] == "fantasy"
    assert payload["history"] == [{"role": "assistant", "content": "Opening."}]
    assert payload["kg_html"] == "<html></html>"
    assert payload["eval_result"] == "report"
    assert payload["eval_at"] == "2026-12-01 10:00:00"
    assert payload["engine_file"] == str(tmp_path / RUNTIME_ENGINE_FILENAME)


def test_persist_runtime_session_writes_the_snapshot_before_the_metadata(tmp_path: Path):
    engine = _FakeEngine()
    state = _session_state(engine=engine, kg_html="<html></html>")

    engine_file = persist_runtime_session(session_state=state, save_dir=tmp_path)

    assert engine_file == str(tmp_path / RUNTIME_ENGINE_FILENAME)
    assert (tmp_path / RUNTIME_ENGINE_FILENAME).exists()
    assert engine.metadata_existed_during_save is False

    metadata = load_runtime_session(tmp_path)
    assert metadata is not None
    assert metadata["is_active"] is True
    assert metadata["kg_html"] == "<html></html>"
    assert metadata["engine_file"] == engine_file


def test_persist_runtime_session_without_engine_writes_nothing(tmp_path: Path):
    result = persist_runtime_session(session_state=_session_state(), save_dir=tmp_path)

    assert result is None
    assert not (tmp_path / RUNTIME_SESSION_FILENAME).exists()
    assert not (tmp_path / RUNTIME_ENGINE_FILENAME).exists()
