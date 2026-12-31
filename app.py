"""StoryWeaver — a Streamlit text-adventure and living genealogy folio."""

from __future__ import annotations

import atexit
import html
import os
import signal
import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.engine.game_engine import GameEngine, TurnResult
from src.engine.runtime_session import (
    mark_session_inactive,
    remove_runtime_files,
    runtime_session_path,
)
from src.ui.layout import load_layout
from src.ui.layout.artwork import opening_artwork_html
from src.ui.sections.chat import process_action, render_chat_history, render_chat_input
from src.ui.sections.evaluation import render_evaluation
from src.ui.sections.sidebar import render_sidebar, render_world_panel
from src.ui.state_manager import (
    cleanup_session_state,
    initialize_state,
    is_runtime_session_active,
    persist_runtime_session,
    restore_runtime_session,
    runtime_save_dir,
)

st.set_page_config(
    page_title="StoryWeaver",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_RUNTIME_CLEANUP_REGISTERED = False
_RUNTIME_CLEANED = False

# The folio direction is intentionally light.
st.session_state.ui_mode = "light"


def _cleanup_runtime_files() -> None:
    global _RUNTIME_CLEANED
    if _RUNTIME_CLEANED:
        return
    try:
        mark_session_inactive(runtime_save_dir())
        remove_runtime_files(runtime_save_dir())
    finally:
        _RUNTIME_CLEANED = True


def _register_runtime_cleanup() -> None:
    global _RUNTIME_CLEANUP_REGISTERED
    if _RUNTIME_CLEANUP_REGISTERED or getattr(signal, "_storyweaver_runtime_cleanup_registered", False):
        return
    _RUNTIME_CLEANUP_REGISTERED = True
    setattr(signal, "_storyweaver_runtime_cleanup_registered", True)
    atexit.register(_cleanup_runtime_files)

    # signal.signal() can only be called from the main thread.
    # Streamlit runs the script in a worker thread, so guard against that.
    import threading

    if threading.current_thread() is not threading.main_thread():
        return

    previous_handler = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum, frame):
        _cleanup_runtime_files()
        if callable(previous_handler):
            previous_handler(signum, frame)
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _sigint_handler)


def _format_genre(genre: str) -> str:
    value = genre.strip() or "fantasy"
    return value[:1].upper() + value[1:]


def _render_start_controls() -> None:
    with st.container(key="start_controls"):
        genre_col, start_col = st.columns([1.55, 1.05], gap="small")
        with genre_col:
            st.text_input(
                "Genre",
                key="opening_genre",
                value=st.session_state.get("genre_input", "fantasy"),
                placeholder="Genre — fantasy / sci-fi / mystery",
                label_visibility="collapsed",
            )
        with start_col:
            new_game_clicked = st.button(
                "Start New Game",
                key="start_new_game",
                type="primary",
                width="stretch",
            )

        st.caption("Try fantasy, mystery, or science fiction. Start a new folio whenever you want to change worlds.")

        load_checkpoint_clicked = False
        if st.session_state.show_load_checkpoint_btn and st.session_state.engine is None:
            load_checkpoint_clicked = st.button(
                "Load Checkpoint",
                key="load_checkpoint",
                width="stretch",
            )

        if load_checkpoint_clicked:
            restore_runtime_session(runtime_save_dir(), auto_restore=False)
            if st.session_state.engine is None:
                st.session_state.show_load_checkpoint_btn = True
                st.error("Failed to load the last checkpoint.")
            else:
                st.session_state.show_load_checkpoint_btn = False
                st.rerun()

        if st.session_state.get("paused_engine") is not None and st.button(
            "Resume Current Game", key="resume_game", width="stretch"
        ):
            st.session_state.engine = st.session_state.pop("paused_engine")
            st.rerun()

        if not new_game_clicked:
            return

        genre = (st.session_state.get("opening_genre") or "fantasy").strip() or "fantasy"
        try:
            with st.spinner("Initializing the adventure world…"):
                intent_model_path_raw = st.session_state.intent_model_path or ""
                intent_model_path = intent_model_path_raw.strip() or None
                engine = GameEngine(
                    genre=genre,
                    intent_model_path=intent_model_path,
                    conflict_resolution=st.session_state.kg_conflict_resolution,
                    extraction_mode=st.session_state.kg_extraction_mode,
                    importance_mode=st.session_state.kg_importance_mode,
                    summary_mode=st.session_state.kg_summary_mode,
                )

                result: TurnResult = engine.start_game()
                save_path = engine.save_game()

                st.session_state.engine = engine
                st.session_state.genre_input = genre
                st.session_state.archive_filename = Path(save_path).name
                st.session_state.history = [
                    {"role": "assistant", "content": result.story_text}
                ]
                st.session_state.kg_html = result.kg_html
                st.session_state.options = result.options
                st.session_state.consistency_history = []
                st.session_state.nlu_debug = {}
                st.session_state.eval_result = ""
                st.session_state.eval_auto = {}
                st.session_state.eval_llm = {}
                st.session_state.eval_prev_auto = {}
                st.session_state.eval_prev_llm = {}
                st.session_state.eval_at = ""
                st.session_state.last_elapsed = 0.0
                st.session_state.processing = False
                st.session_state.show_load_checkpoint_btn = False
                cleanup_session_state()
                persist_runtime_session()
                st.session_state.pop("paused_engine", None)
        except Exception as exc:
            st.session_state.engine = None
            st.error(f"Failed to start game: {exc}")
            return

        st.rerun()


def _render_opening() -> None:
    with st.container(key="opening_cover"):
        copy_col, art_col = st.columns([11, 9], gap="large")
        with copy_col:
            with st.container(key="opening_copy"):
                st.markdown(
                    """
<div class="opening-copy">
  <h1>Your choices <em>grow a world.</em></h1>
  <p class="opening-lede">Begin with a genre, then shape a story whose people, places, and consequences stay visible. Follow the graph to see what changed after each turn.</p>
</div>
""",
                    unsafe_allow_html=True,
                )
                _render_start_controls()
        with art_col:
            with st.container(key="opening_art_column"):
                st.markdown(opening_artwork_html(), unsafe_allow_html=True)

        st.markdown(
            """
<ol class="opening-steps" aria-label="How a folio grows">
  <li>
    <span class="step-index">01</span>
    <div class="step-copy">
      <strong>Name a genre</strong>
      <span>Begin with a world to enter, from fantasy to mystery or science fiction.</span>
    </div>
  </li>
  <li>
    <span class="step-index">02</span>
    <div class="step-copy">
      <strong>Make a move</strong>
      <span>Choose a branch or write any action; every turn leaves a trace.</span>
    </div>
  </li>
  <li>
    <span class="step-index">03</span>
    <div class="step-copy">
      <strong>Explore the graph</strong>
      <span>See the story, its relationships, and what changed side by side.</span>
    </div>
  </li>
</ol>
""",
            unsafe_allow_html=True,
        )


def _render_branch_options() -> None:
    options = st.session_state.get("options") or []
    if not options:
        return

    turn_key = len(st.session_state.get("history") or [])
    busy = bool(st.session_state.get("processing", False))
    st.markdown(
        """
<section class="branch-heading">
  <h3>Branch options</h3>
  <p>Choose a direction, or write a free-form action in the field below.</p>
</section>
""",
        unsafe_allow_html=True,
    )

    for idx, option in enumerate(options):
        text = str(getattr(option, "text", option) or "")
        intent = html.escape(str(getattr(option, "intent_hint", "") or ""))
        risk = html.escape(str(getattr(option, "risk_level", "") or ""))

        with st.container(key=f"branch_option_{turn_key}_{idx}"):
            meta_parts: list[str] = []
            if intent:
                meta_parts.append(f"<span><b>Intent</b> {intent}</span>")
            if risk:
                meta_parts.append(f"<span><b>Risk</b> {risk}</span>")
            if meta_parts:
                st.markdown(
                    f"<div class='option-meta'>{' '.join(meta_parts)}</div>",
                    unsafe_allow_html=True,
                )

            if st.button(
                f"{idx + 1}. {text}",
                key=f"opt_{idx}_{turn_key}",
                disabled=busy,
                width="stretch",
            ):
                process_action(text)


def _render_game() -> None:
    engine = st.session_state.engine
    history = st.session_state.get("history") or []
    turn_count = sum(1 for message in history if message.get("role") == "user")
    genre_label = html.escape(
        _format_genre(str(getattr(engine, "genre", "fantasy") or "fantasy"))
    )

    archive_filename = str(st.session_state.get("archive_filename") or "").strip()
    archive_html = ""
    if archive_filename:
        archive_html = (
            f"<span>Archive <code>{html.escape(archive_filename)}</code></span>"
        )

    st.markdown(
        f"""
<header class="game-folio-head">
  <h1>{genre_label} folio</h1>
  <div class="folio-meta">
    <span>Turn {turn_count:02d}</span>
    {archive_html}
  </div>
</header>
""",
        unsafe_allow_html=True,
    )

    story_col, world_col = st.columns([11, 9], gap="large")
    with story_col:
        with st.container(key="story_pane"):
            render_chat_history()
            _render_branch_options()
            if st.session_state.get("last_elapsed", 0) > 0:
                st.caption(
                    f"Generation time for this turn: {st.session_state.last_elapsed:.2f}s"
                )
            render_chat_input()

    with world_col:
        with st.container(key="world_pane"):
            render_world_panel()

    render_evaluation()


initialize_state()
if "show_load_checkpoint_btn" not in st.session_state:
    st.session_state.show_load_checkpoint_btn = True
if "archive_filename" not in st.session_state:
    st.session_state.archive_filename = ""

_register_runtime_cleanup()
if st.session_state.get("paused_engine") is None:
    restore_runtime_session(runtime_save_dir(), auto_restore=True)

_runtime_save_path = runtime_session_path(runtime_save_dir())
st.session_state.show_load_checkpoint_btn = (
    st.session_state.engine is None
    and st.session_state.get("paused_engine") is None
    and _runtime_save_path.exists()
    and not is_runtime_session_active(runtime_save_dir())
)

load_layout()

if st.session_state.engine is None:
    _render_opening()
else:
    _render_game()

render_sidebar()
