"""Offline tests for the sidebar tools and the single world-folio panel."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from src.ui.sections import sidebar


class _FakeState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class _Context:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class _SidebarContext(_Context):
    def __init__(self, parent):
        self._parent = parent

    def __enter__(self):
        self._parent.sidebar_calls += 1
        return self


class _FakeColumn:
    def __init__(self, metrics):
        self._metrics = metrics

    def metric(self, label, value):
        self._metrics.append((label, value))


class _FakeStreamlit:
    def __init__(self, state):
        self.session_state = _FakeState(state)
        self.markdown_calls = []
        self.captions = []
        self.metrics = []
        self.expanders = []
        self.selectboxes = []
        self.buttons = []
        self.download_buttons = []
        self.progress_calls = []
        self.line_charts = []
        self.alerts = []
        self.spinners = []
        self.sidebar_calls = 0
        self.sidebar = _SidebarContext(self)

    def markdown(self, body, unsafe_allow_html=False):
        self.markdown_calls.append(body)

    def caption(self, body):
        self.captions.append(body)

    def columns(self, count):
        return [_FakeColumn(self.metrics) for _ in range(count)]

    def expander(self, label, expanded=False):
        self.expanders.append(label)
        return _Context()

    def selectbox(self, label, options, index=0, **kwargs):
        self.selectboxes.append((label, list(options)))
        return options[index]

    def button(self, label, **kwargs):
        self.buttons.append(label)
        return False

    def download_button(self, label, data, **kwargs):
        self.download_buttons.append((label, data))
        return False

    def progress(self, value, text=""):
        self.progress_calls.append((value, text))

    def line_chart(self, data, **kwargs):
        self.line_charts.append(list(data))

    def success(self, message):
        self.alerts.append(("success", message))

    def error(self, message):
        self.alerts.append(("error", message))

    def info(self, message):
        self.alerts.append(("info", message))

    def spinner(self, text):
        self.spinners.append(text)
        return _Context()


class _FakeTurnState:
    def __init__(self, turn_id):
        self.turn_id = turn_id


class _FakeKG:
    def __init__(self, edges):
        self.num_edges = edges


class _FakeEngine:
    def __init__(
        self,
        *,
        turn_id=3,
        entities=3,
        edges=4,
        html="<html>fresh graph</html>",
        error=None,
    ):
        self.state = _FakeTurnState(turn_id)
        self.kg = _FakeKG(edges)
        self.kg_entity_names = [f"entity-{index}" for index in range(entities)]
        self.turn_conflict_counts = [0, 1]
        self.conflict_resolution = "keep_latest"
        self.extraction_mode = "story_only"
        self.summary_mode = "flat"
        self.importance_mode = "degree_only"
        self._html = html
        self._error = error
        self.render_calls = 0

    def render_graph_html(self):
        self.render_calls += 1
        if self._error is not None:
            raise self._error
        return self._html


@pytest.fixture
def ui(monkeypatch):
    def build(state):
        fake_st = _FakeStreamlit(state)
        component_calls = []

        def fake_html(html, height=None, scrolling=False, **kwargs):
            component_calls.append(
                {"html": html, "height": height, "scrolling": scrolling, **kwargs}
            )

        monkeypatch.setattr(sidebar, "st", fake_st)
        monkeypatch.setattr(
            sidebar,
            "components",
            SimpleNamespace(html=fake_html),
        )
        return fake_st, component_calls

    return build


def _base_state(**overrides):
    state = {
        "engine": None,
        "kg_html": "",
        "history": [],
        "consistency_history": [],
        "nlu_debug": {},
        "processing": False,
        "kg_conflict_resolution": "llm_arbitrate",
        "kg_extraction_mode": "dual_extract",
        "kg_summary_mode": "layered",
        "kg_importance_mode": "composite",
        "intent_model_path": "",
    }
    state.update(overrides)
    return state


def test_render_world_panel_takes_no_arguments():
    assert list(inspect.signature(sidebar.render_world_panel).parameters) == []


def test_world_panel_uses_cached_graph_and_real_turn(ui):
    engine = _FakeEngine(turn_id=3, entities=3, edges=4)
    fake_st, component_calls = ui(
        _base_state(engine=engine, kg_html="<html>cached graph</html>")
    )

    sidebar.render_world_panel()

    assert len(component_calls) == 1
    assert component_calls[0]["html"] == "<html>cached graph</html>"
    assert component_calls[0]["height"] >= 600
    assert component_calls[0]["scrolling"] is True
    assert engine.render_calls == 0

    rendered = "\n".join(fake_st.markdown_calls)
    assert "世界谱系" in rendered
    assert "第 <b>3</b> 回合" in rendered
    assert "<b>3</b> 实体" in rendered
    assert "<b>4</b> 关系" in rendered
    assert "#FAF8F1" in rendered
    assert "#103F34" in rendered
    assert "#AD3925" in rendered


def test_world_panel_falls_back_to_engine_and_caches_html(ui):
    engine = _FakeEngine(html="<html>fresh graph</html>")
    fake_st, component_calls = ui(_base_state(engine=engine, kg_html=""))

    sidebar.render_world_panel()

    assert engine.render_calls == 1
    assert fake_st.session_state.kg_html == "<html>fresh graph</html>"
    assert len(component_calls) == 1
    assert component_calls[0]["html"] == "<html>fresh graph</html>"
    assert any("正在生成世界谱系" in spinner for spinner in fake_st.spinners)


def test_world_panel_error_state_is_safe_and_escaped(ui):
    engine = _FakeEngine(error=RuntimeError("boom <script>alert(1)</script>"))
    fake_st, component_calls = ui(_base_state(engine=engine, kg_html=""))

    sidebar.render_world_panel()

    assert component_calls == []
    rendered = "\n".join(fake_st.markdown_calls)
    assert "世界谱系暂时无法生成" in rendered
    assert "boom &lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>alert(1)</script>" not in rendered
    assert fake_st.session_state.kg_html == ""


def test_world_panel_shows_empty_state_without_game(ui):
    fake_st, component_calls = ui(_base_state())

    sidebar.render_world_panel()

    assert component_calls == []
    rendered = "\n".join(fake_st.markdown_calls)
    assert "世界谱系尚未展开" in rendered
    assert "尚未开局" in rendered
    assert "<b>0</b> 实体" in rendered
    assert "<b>0</b> 关系" in rendered


def test_world_panel_can_show_cached_html_before_engine_exists(ui):
    fake_st, component_calls = ui(_base_state(kg_html="<html>restored graph</html>"))

    sidebar.render_world_panel()

    assert len(component_calls) == 1
    assert component_calls[0]["html"] == "<html>restored graph</html>"
    rendered = "\n".join(fake_st.markdown_calls)
    assert "尚未开局" in rendered


def test_world_panel_turn_falls_back_to_story_history(ui):
    engine = _FakeEngine()
    engine.state = SimpleNamespace()
    fake_st, _ = ui(
        _base_state(
            engine=engine,
            kg_html="<html>graph</html>",
            history=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
        )
    )

    sidebar.render_world_panel()

    rendered = "\n".join(fake_st.markdown_calls)
    assert "第 <b>2</b> 回合" in rendered


def test_render_sidebar_keeps_tools_stats_and_download_without_graph(ui, tmp_path, monkeypatch):
    save_file = tmp_path / "save1.json"
    save_file.write_text(
        json.dumps(
            {
                "state": {"turn_id": 2, "genre": "fantasy"},
                "genre": "fantasy",
                "save_title": "Night Watch",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sidebar, "runtime_save_dir", lambda: tmp_path)
    engine = _FakeEngine()
    fake_st, component_calls = ui(
        _base_state(
            engine=engine,
            history=[
                {"role": "assistant", "content": "Opening"},
                {"role": "user", "content": "Enter the forest"},
                {"role": "assistant", "content": "The trees part."},
                {"role": "user", "content": "Follow the trail"},
            ],
            consistency_history=[0.8, 0.9],
            nlu_debug={
                "resolved_input": "follow the trail",
                "intent": "explore",
                "confidence": 0.91,
                "intent_backend": "rule_fallback",
                "intent_model_loaded": False,
                "entities": ["trail"],
            },
        )
    )

    sidebar.render_sidebar()

    assert fake_st.sidebar_calls == 1
    assert fake_st.metrics == [("Turns", 2), ("Entities", 3), ("Conflicts", 1)]
    assert fake_st.expanders == [
        "NLU Parsing Details",
        "Save / Load",
        "KG Strategy Settings",
    ]
    assert ("Choose a save slot", [0]) in fake_st.selectboxes
    assert "Load Selected Save" in fake_st.buttons
    assert fake_st.download_buttons
    assert fake_st.download_buttons[0][0] == "Download Full Story"
    assert "[Player]: Enter the forest" in fake_st.download_buttons[0][1]
    assert any("Available saves: 1" in caption for caption in fake_st.captions)
    assert any(
        "Strategy: keep_latest | story_only | flat | degree_only" in caption
        for caption in fake_st.captions
    )
    assert len(fake_st.progress_calls) == 2
    assert fake_st.line_charts == [[0.8, 0.9]]
    assert component_calls == []
    rendered = "\n".join(fake_st.markdown_calls)
    for heading in ("Dashboard", "Consistency Trend", "Settings"):
        assert heading in rendered
    for token in ("#FAF8F1", "#103F34", "#AD3925"):
        assert token in rendered


def test_render_sidebar_empty_state_keeps_all_controls(ui, tmp_path, monkeypatch):
    monkeypatch.setattr(sidebar, "runtime_save_dir", lambda: tmp_path)
    fake_st, component_calls = ui(_base_state())

    sidebar.render_sidebar()

    assert fake_st.metrics == [("Turns", 0), ("Entities", 0), ("Conflicts", 0)]
    assert fake_st.expanders == [
        "NLU Parsing Details",
        "Save / Load",
        "KG Strategy Settings",
    ]
    assert any("No save files found yet" in caption for caption in fake_st.captions)
    assert any("NLU parsing details will appear" in caption for caption in fake_st.captions)
    assert any("Consistency scores appear" in caption for caption in fake_st.captions)
    assert fake_st.download_buttons == []
    assert component_calls == []
