"""Offline Streamlit AppTest regressions for the folio game flow."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from config import settings
from src.engine import game_engine as engine_module
from src.engine.game_engine import TurnResult
from src.engine.runtime_session import (
    runtime_engine_path,
    save_runtime_session,
    serialize_options,
)
from src.nlg.option_generator import StoryOption
from src.ui import state_manager
from src.ui.sections import sidebar


APP_PATH = Path(__file__).resolve().parents[2] / "app.py"
_NEW_GAME_PATTERN = re.compile(
    r"\b(?:new\s+(?:game|folio|story)|start\s+over|restart)\b",
    re.IGNORECASE,
)


class _FakeRuntime:
    def __init__(self, save_dir: Path) -> None:
        self.save_dir = save_dir
        self.instances: list[Any] = []
        self.starts: list[dict[str, Any]] = []
        self.turns: list[dict[str, Any]] = []
        self.archive_paths: list[Path] = []
        self.loaded_paths: list[Path] = []
        self.graph_renders: list[str] = []
        self._save_counter = 0
        self.engine_cls: type | None = None

    def create_engine(self, genre: str) -> Any:
        assert self.engine_cls is not None
        return self.engine_cls(genre=genre)


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    save_dir = tmp_path / "folio_saves"
    monkeypatch.setattr(settings, "KG_SAVE_DIR", save_dir)
    runtime = _FakeRuntime(save_dir)

    class FakeEngine:
        def __init__(
            self,
            genre: str = "fantasy",
            intent_model_path: str | None = None,
            auto_load_nlu: bool = True,
            conflict_resolution: str | None = None,
            extraction_mode: str | None = None,
            importance_mode: str | None = None,
            summary_mode: str | None = None,
            **extra: Any,
        ) -> None:
            self.runtime = runtime
            self.genre = genre
            self.intent_model_path = intent_model_path
            self.auto_load_nlu = auto_load_nlu
            self.extra_init = extra
            self.conflict_resolution = conflict_resolution or "keep_latest"
            self.extraction_mode = extraction_mode or "dual_extract"
            self.importance_mode = importance_mode or "composite"
            self.summary_mode = summary_mode or "layered"
            self.state = SimpleNamespace(turn_id=0, story_history=[])
            self.kg = SimpleNamespace(num_edges=0)
            self.kg_entity_names: list[str] = []
            self.turn_conflict_counts: list[int] = []
            self.options: list[StoryOption] = []
            self.kg_html = ""
            runtime.instances.append(self)

        def start_game(self) -> TurnResult:
            self.state = SimpleNamespace(
                turn_id=0,
                story_history=[
                    {
                        "role": "narrator",
                        "text": f"The {self.genre} harbor wakes under a brass moon.",
                    }
                ],
            )
            self.kg = SimpleNamespace(num_edges=1)
            self.kg_entity_names = ["Mara", "Brass Moon Harbor"]
            self.turn_conflict_counts = []
            self.options = [
                StoryOption("Question the ferryman", "dialogue", "low"),
                StoryOption("Walk the moonlit pier", "explore", "medium"),
            ]
            self.kg_html = (
                "<html><body>"
                f"<p>{html.escape(self.genre)} opening graph</p>"
                "</body></html>"
            )
            runtime.starts.append(
                {
                    "genre": self.genre,
                    "intent_model_path": self.intent_model_path,
                    "conflict_resolution": self.conflict_resolution,
                    "extraction_mode": self.extraction_mode,
                    "importance_mode": self.importance_mode,
                    "summary_mode": self.summary_mode,
                }
            )
            return TurnResult(
                story_text=self.state.story_history[0]["text"],
                options=list(self.options),
                nlu_debug={},
                kg_html=self.kg_html,
                conflicts=[],
                kg_node_count=len(self.kg_entity_names),
                kg_edge_count=self.kg.num_edges,
            )

        def process_turn(self, player_input: str) -> TurnResult:
            self.state.turn_id += 1
            reply = (
                f"Turn {self.state.turn_id}: the harbor answers "
                f"\u201c{player_input}\u201d."
            )
            self.state.story_history.extend(
                [
                    {"role": "player", "text": player_input},
                    {"role": "narrator", "text": reply},
                ]
            )
            self.kg_entity_names.append(f"Trace {self.state.turn_id}")
            self.kg = SimpleNamespace(num_edges=self.kg.num_edges + 1)
            self.turn_conflict_counts.append(0)
            self.options = [
                StoryOption(
                    f"Follow the trace from turn {self.state.turn_id}",
                    "explore",
                    "low",
                )
            ]
            self.kg_html = (
                "<html><body>"
                f"<p>turn {self.state.turn_id} graph: "
                f"{html.escape(player_input)}</p>"
                "</body></html>"
            )
            runtime.turns.append(
                {
                    "genre": self.genre,
                    "turn_id": self.state.turn_id,
                    "input": player_input,
                }
            )
            return TurnResult(
                story_text=reply,
                options=list(self.options),
                nlu_debug={
                    "resolved_input": player_input,
                    "intent": "explore",
                    "confidence": 0.91,
                    "intent_backend": "rule_fallback",
                    "intent_model_loaded": False,
                    "entities": ["harbor"],
                },
                kg_html=self.kg_html,
                conflicts=[],
                kg_node_count=len(self.kg_entity_names),
                kg_edge_count=self.kg.num_edges,
            )

        def save_game(self, filepath: str | None = None) -> str:
            if filepath is None:
                runtime._save_counter += 1
                slug = re.sub(r"[^a-z0-9]+", "-", self.genre.lower()).strip("-")
                filename = f"folio-{slug or 'story'}-{runtime._save_counter:02d}.json"
                path = runtime.save_dir / filename
                runtime.archive_paths.append(path)
            else:
                path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            snapshot = {
                "genre": self.genre,
                "save_title": "Synthetic Folio",
                "state": {
                    "turn_id": self.state.turn_id,
                    "genre": self.genre,
                    "story_history": list(self.state.story_history),
                },
                "options": serialize_options(self.options),
                "kg_html": self.kg_html,
                "kg_entity_names": list(self.kg_entity_names),
                "kg_edge_count": int(self.kg.num_edges),
                "turn_conflict_counts": list(self.turn_conflict_counts),
                "conflict_resolution": self.conflict_resolution,
                "extraction_mode": self.extraction_mode,
                "importance_mode": self.importance_mode,
                "summary_mode": self.summary_mode,
            }
            path.write_text(
                json.dumps(snapshot, ensure_ascii=False),
                encoding="utf-8",
            )
            return str(path)

        def load_game(self, filepath: str) -> None:
            path = Path(filepath)
            runtime.loaded_paths.append(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            state_data = data.get("state", {})
            self.genre = str(data.get("genre", state_data.get("genre", self.genre)))
            self.state = SimpleNamespace(
                turn_id=int(state_data.get("turn_id", 0)),
                story_history=list(state_data.get("story_history", [])),
            )
            self.kg_html = str(data.get("kg_html", ""))
            self.kg_entity_names = list(data.get("kg_entity_names", []))
            self.kg = SimpleNamespace(num_edges=int(data.get("kg_edge_count", 0)))
            self.turn_conflict_counts = list(data.get("turn_conflict_counts", []))
            self.conflict_resolution = str(
                data.get("conflict_resolution", self.conflict_resolution)
            )
            self.extraction_mode = str(
                data.get("extraction_mode", self.extraction_mode)
            )
            self.importance_mode = str(
                data.get("importance_mode", self.importance_mode)
            )
            self.summary_mode = str(data.get("summary_mode", self.summary_mode))
            self.options = [
                StoryOption(
                    text=str(item.get("text", "")),
                    intent_hint=str(item.get("intent_hint", "other")),
                    risk_level=str(item.get("risk_level", "medium")),
                )
                for item in data.get("options", [])
                if isinstance(item, dict) and str(item.get("text", "")).strip()
            ]

        def regenerate_options(self, story_text: str) -> list[StoryOption]:
            return list(self.options) or [
                StoryOption("Continue from the restored page", "explore", "low")
            ]

        def render_graph_html(self) -> str:
            runtime.graph_renders.append(self.kg_html)
            return self.kg_html

    runtime.engine_cls = FakeEngine
    monkeypatch.setattr(engine_module, "GameEngine", FakeEngine)
    monkeypatch.setattr(state_manager, "GameEngine", FakeEngine)
    monkeypatch.setattr(sidebar, "GameEngine", FakeEngine)
    return runtime

def _assert_clean(app: AppTest) -> None:
    exceptions = [str(element.value) for element in app.exception]
    assert not exceptions, "Streamlit app raised: " + " | ".join(exceptions)
    errors = [str(element.value) for element in app.error]
    assert not errors, "Streamlit app showed an error: " + " | ".join(errors)


def _all_buttons(app: AppTest) -> list[Any]:
    return list(app.main.button) + list(app.sidebar.button)


def _main_button_by_label(app: AppTest, label: str) -> Any:
    matches = [button for button in app.main.button if button.label == label]
    assert matches, (
        f"Expected a main-area button labelled {label!r}; "
        f"found {[button.label for button in app.main.button]!r}"
    )
    return matches[0]


def _main_genre_input(app: AppTest) -> Any:
    matches = [
        element
        for element in app.main.text_input
        if element.label == "Genre" or element.key == "genre_input"
    ]
    assert matches, (
        "Expected the opening Genre input; "
        f"found {[(element.label, element.key) for element in app.text_input]!r}"
    )
    return matches[0]


def _branch_button(app: AppTest, index: int = 0) -> Any:
    prefix = f"{index + 1}. "
    matches = [
        button
        for button in app.main.button
        if str(button.label).startswith(prefix) and not bool(button.disabled)
    ]
    assert matches, (
        f"Expected an enabled branch button starting with {prefix!r}; "
        f"found {[button.label for button in app.main.button]!r}"
    )
    return matches[0]


def _new_game_entry(app: AppTest) -> Any:
    matches = [
        button
        for button in _all_buttons(app)
        if button.key != "load_checkpoint"
        and _NEW_GAME_PATTERN.search(str(button.label))
    ]
    assert matches, (
        "Expected an in-game control to start a new game; "
        f"found buttons {[button.label for button in _all_buttons(app)]!r}"
    )
    return matches[0]


def _iframe_srcdocs(app: AppTest) -> list[str]:
    nodes = [
        node
        for node in (*app.main, *app.sidebar)
        if getattr(node, "type", None) == "iframe"
    ]
    return [str(getattr(node.proto, "srcdoc", "")) for node in nodes]


def _main_markdown(app: AppTest) -> str:
    return "\n".join(str(element.value) for element in app.main.markdown)


def _seed_game_session(
    runtime: _FakeRuntime, genre: str = "mystery"
) -> tuple[AppTest, Any]:
    engine = runtime.create_engine(genre)
    opening = engine.start_game()
    archive_path = engine.save_game()
    app = AppTest.from_file(APP_PATH, default_timeout=10)
    app.session_state["engine"] = engine
    app.session_state["history"] = [
        {"role": "assistant", "content": opening.story_text}
    ]
    app.session_state["options"] = opening.options
    app.session_state["kg_html"] = opening.kg_html
    app.session_state["archive_filename"] = Path(archive_path).name
    app.session_state["consistency_history"] = []
    app.session_state["chat_fold_mode"] = False
    app.session_state["processing"] = False
    app.run()
    _assert_clean(app)
    return app, engine


def _write_runtime_fixture(
    runtime: _FakeRuntime,
    save_dir: Path,
    *,
    is_active: bool,
) -> dict[str, Any]:
    engine = runtime.create_engine("mystery")
    opening = engine.start_game()
    turn = engine.process_turn("Consult the archivist")
    engine_file = runtime_engine_path(save_dir)
    engine.save_game(str(engine_file))
    history = [
        {"role": "assistant", "content": opening.story_text},
        {"role": "user", "content": "Consult the archivist"},
        {"role": "assistant", "content": turn.story_text},
    ]
    payload = {
        "version": 1,
        "genre": "mystery",
        "history": history,
        "consistency_history": [1.0],
        "kg_html": turn.kg_html,
        "options": serialize_options(turn.options),
        "nlu_debug": turn.nlu_debug,
        "chat_fold_mode": False,
        "last_elapsed": 0.25,
        "intent_model_path": "",
        "kg_conflict_resolution": engine.conflict_resolution,
        "kg_extraction_mode": engine.extraction_mode,
        "kg_importance_mode": engine.importance_mode,
        "kg_summary_mode": engine.summary_mode,
        "eval_result": "",
        "eval_auto": {},
        "eval_llm": {},
        "eval_prev_auto": {},
        "eval_prev_llm": {},
        "eval_at": "",
        "engine_file": str(engine_file),
    }
    save_runtime_session(save_dir, payload, is_active=is_active)
    return {
        "engine": engine,
        "turn": turn,
        "history": history,
        "options": turn.options,
        "engine_file": engine_file,
    }


def _assert_restored_session(app: AppTest, fixture: dict[str, Any]) -> None:
    _assert_clean(app)
    restored = app.session_state["engine"]
    assert restored.genre == "mystery"
    assert restored.state.turn_id == 1
    assert app.session_state["history"] == fixture["history"]
    assert [option.text for option in app.session_state["options"]] == [
        option.text for option in fixture["options"]
    ]
    assert fixture["engine_file"] in restored.runtime.loaded_paths
    assert any(
        "turn 1 graph: Consult the archivist" in srcdoc
        for srcdoc in _iframe_srcdocs(app)
    )
    assert "Mystery folio" in _main_markdown(app)


def test_opening_genre_starts_game_without_widget_writeback_error(fake_runtime):
    app = AppTest.from_file(APP_PATH, default_timeout=10).run()
    _assert_clean(app)
    assert "Genre" in [element.label for element in app.main.text_input]

    _main_genre_input(app).set_value("mystery")
    _main_button_by_label(app, "Start New Game").click()
    app.run()
    _assert_clean(app)

    engine = app.session_state["engine"]
    assert engine is not None
    assert engine.genre == "mystery"
    assert fake_runtime.starts[-1]["genre"] == "mystery"
    assert [message["role"] for message in app.session_state["history"]] == [
        "assistant"
    ]
    assert app.session_state["history"][0]["content"] == (
        "The mystery harbor wakes under a brass moon."
    )
    assert [option.text for option in app.session_state["options"]] == [
        "Question the ferryman",
        "Walk the moonlit pier",
    ]
    assert any(
        "mystery opening graph" in srcdoc for srcdoc in _iframe_srcdocs(app)
    )
    assert "Mystery folio" in _main_markdown(app)
    archive_filename = app.session_state["archive_filename"]
    assert archive_filename.startswith("folio-mystery-")
    archive_path = fake_runtime.save_dir / archive_filename
    assert archive_path.is_file()
    assert archive_path.resolve().is_relative_to(fake_runtime.save_dir.resolve())


def test_branch_and_free_form_actions_update_story_and_graph(fake_runtime):
    app, engine = _seed_game_session(fake_runtime, genre="mystery")

    assert any(
        "mystery opening graph" in srcdoc for srcdoc in _iframe_srcdocs(app)
    )
    branch = _branch_button(app)
    assert branch.label == "1. Question the ferryman"
    branch.click()
    app.run()
    _assert_clean(app)

    assert [entry["input"] for entry in fake_runtime.turns] == [
        "Question the ferryman"
    ]
    assert engine.state.turn_id == 1
    assert [message["role"] for message in app.session_state["history"]] == [
        "assistant",
        "user",
        "assistant",
    ]
    assert app.session_state["history"][1]["content"] == "Question the ferryman"
    assert "Turn 1: the harbor answers" in app.session_state["history"][2]["content"]
    assert _branch_button(app).label == "1. Follow the trace from turn 1"
    assert any(
        "turn 1 graph: Question the ferryman" in srcdoc
        for srcdoc in _iframe_srcdocs(app)
    )

    app.chat_input[0].set_value("Ask the archivist about the sealed letter")
    app.run()
    _assert_clean(app)

    assert [entry["input"] for entry in fake_runtime.turns] == [
        "Question the ferryman",
        "Ask the archivist about the sealed letter",
    ]
    assert engine.state.turn_id == 2
    assert len(app.session_state["history"]) == 5
    assert (
        app.session_state["history"][-2]["content"]
        == "Ask the archivist about the sealed letter"
    )
    assert "Turn 2: the harbor answers" in app.session_state["history"][-1]["content"]
    assert _branch_button(app).label == "1. Follow the trace from turn 2"
    assert any(
        "turn 2 graph: Ask the archivist about the sealed letter" in srcdoc
        for srcdoc in _iframe_srcdocs(app)
    )
    assert "Ask the archivist about the sealed letter" in _main_markdown(app)


def test_in_game_new_game_entry_returns_to_opening_and_replaces_session(
    fake_runtime,
):
    app, first_engine = _seed_game_session(fake_runtime, genre="mystery")

    _new_game_entry(app).click()
    app.run()
    _assert_clean(app)

    assert app.session_state["engine"] is None
    _main_genre_input(app).set_value("science fiction")
    _main_button_by_label(app, "Start New Game").click()
    app.run()
    _assert_clean(app)

    replacement = app.session_state["engine"]
    assert replacement is not None
    assert replacement is not first_engine
    assert replacement.genre == "science fiction"
    assert fake_runtime.starts[-1]["genre"] == "science fiction"
    assert [message["role"] for message in app.session_state["history"]] == [
        "assistant"
    ]
    assert app.session_state["history"][0]["content"] == (
        "The science fiction harbor wakes under a brass moon."
    )
    assert any(
        "science fiction opening graph" in srcdoc
        for srcdoc in _iframe_srcdocs(app)
    )
    assert "Science fiction folio" in _main_markdown(app)


def test_failed_restart_can_resume_current_story(fake_runtime, monkeypatch):
    app, original = _seed_game_session(fake_runtime)
    history = list(app.session_state["history"])
    _new_game_entry(app).click()
    app.run()

    def fail_start(self):
        raise RuntimeError("offline fixture unavailable")

    monkeypatch.setattr(type(original), "start_game", fail_start)
    _main_button_by_label(app, "Start New Game").click()
    app.run()
    assert any("offline fixture unavailable" in error.value for error in app.error)
    _main_button_by_label(app, "Resume Current Game").click()
    app.run()
    _assert_clean(app)
    assert app.session_state["engine"] is original
    assert app.session_state["history"] == history


def test_active_runtime_session_restores_from_temp_directory(fake_runtime):
    fixture = _write_runtime_fixture(
        fake_runtime,
        fake_runtime.save_dir,
        is_active=True,
    )

    app = AppTest.from_file(APP_PATH, default_timeout=10).run()

    _assert_restored_session(app, fixture)
    assert all(
        path.resolve().is_relative_to(fake_runtime.save_dir.resolve())
        for path in fake_runtime.archive_paths + fake_runtime.loaded_paths
    )


def test_inactive_temp_checkpoint_restores_when_load_button_is_clicked(
    fake_runtime,
):
    fixture = _write_runtime_fixture(
        fake_runtime,
        fake_runtime.save_dir,
        is_active=False,
    )
    app = AppTest.from_file(APP_PATH, default_timeout=10).run()
    _assert_clean(app)

    assert app.session_state["engine"] is None
    _main_genre_input(app)
    _main_button_by_label(app, "Load Checkpoint").click()
    app.run()

    _assert_restored_session(app, fixture)
    assert all(
        path.resolve().is_relative_to(fake_runtime.save_dir.resolve())
        for path in fake_runtime.archive_paths + fake_runtime.loaded_paths
    )
