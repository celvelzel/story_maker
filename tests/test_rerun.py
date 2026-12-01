"""Test Streamlit rerun behavior.

The probe used to live directly in this module, so importing it executed Streamlit
code at collection time. The script now lives in ``tests/rerun_app.py`` and is
driven here through ``streamlit.testing.v1.AppTest``, which also lets us assert
the session-state projection instead of only printing it.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="streamlit is only required for the UI path")

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).with_name("rerun_app.py")
RUN_TIMEOUT_SECONDS = 30.0


def _markdown_values(app: AppTest) -> list[str]:
    return [element.value for element in app.markdown]


@pytest.mark.ui
def test_rerun_starts_without_cached_graph():
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=RUN_TIMEOUT_SECONDS)

    assert not app.exception
    assert "Condition 1: FALSE" in _markdown_values(app)
    assert app.session_state.counter == 0
    assert app.session_state.kg_html == ""


@pytest.mark.ui
def test_rerun_keeps_cached_graph_after_action():
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=RUN_TIMEOUT_SECONDS)

    app.button[0].click().run(timeout=RUN_TIMEOUT_SECONDS)

    assert not app.exception
    assert "Condition 1: TRUE" in _markdown_values(app)
    assert "-> Rendering cached kg_html" in _markdown_values(app)
    assert app.session_state.counter == 1
    assert "Counter: 1" in app.session_state.kg_html


@pytest.mark.ui
def test_rerun_clear_resets_session_state():
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=RUN_TIMEOUT_SECONDS)
    app.button[0].click().run(timeout=RUN_TIMEOUT_SECONDS)

    app.button[1].click().run(timeout=RUN_TIMEOUT_SECONDS)

    assert not app.exception
    assert "Condition 1: FALSE" in _markdown_values(app)
    assert app.session_state.counter == 0
    assert app.session_state.engine is None
    assert app.session_state.kg_html == ""
