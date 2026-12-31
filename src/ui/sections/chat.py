"""Chat history and input rendering for StoryWeaver."""

from __future__ import annotations

import logging
import time
from typing import Any

import streamlit as st

from src.engine.game_engine import GameEngine, TurnResult
from src.ui.layout.artwork import avatar_path
from src.ui.state_manager import persist_runtime_session

logger = logging.getLogger(__name__)

__all__ = ["process_action", "render_chat_history", "render_chat_input"]


def process_action(action: str) -> None:
    """Run a player action through the engine and update the session state.

    处理玩家行动：将玩家输入传递给游戏引擎，更新会话状态。
    包括：处理回合、更新聊天历史、更新知识图谱、跟踪一致性。
    """
    # 双重检查防止竞态条件
    if st.session_state.get("processing", False):
        return
    engine: GameEngine | None = st.session_state.engine
    if engine is None:
        st.warning("Please start a new game before entering an action.")
        return

    # 使用原子操作设置 processing 状态
    st.session_state.processing = True
    start = time.time()
    st.session_state.history.append({"role": "user", "content": action})

    try:
        with st.spinner("Processing your action..."):
            result: TurnResult = engine.process_turn(action)

            assistant_msg = result.story_text
            if result.conflicts:
                assistant_msg += "\n\n*World-consistency notes:*\n" + "\n".join(
                    f"- {conflict}" for conflict in result.conflicts
                )
            st.session_state.history.append({"role": "assistant", "content": assistant_msg})

            st.session_state.kg_html = result.kg_html
            st.session_state.options = result.options
            if result.nlu_debug:
                st.session_state.nlu_debug = result.nlu_debug

            # Consistency tracking (1.0 = perfect, decreases with conflicts)
            n_conflicts = len(result.conflicts)
            score = 1.0 if n_conflicts == 0 else max(0.0, 1.0 - n_conflicts * 0.2)
            st.session_state.consistency_history.append(score)

    except Exception as exc:
        logger.exception("Failed to process player action")
        st.error(f"Action processing failed: {exc}")
        st.session_state.history.append(
            {
                "role": "assistant",
                "content": "Failed to process this action due to an internal error. Please try again.",
            }
        )
    finally:
        # 确保 elapsed 和 processing 状态正确更新
        st.session_state.last_elapsed = time.time() - start
        st.session_state.processing = False
        persist_runtime_session()

    st.rerun()


def _build_turn_pairs(history: list[dict[str, Any]]) -> tuple[str, list[tuple[int, str, str]]]:
    """Return opening narration and user-assistant turn pairs."""
    opening = ""
    pairs: list[tuple[int, str, str]] = []
    i = 0

    if history and history[0].get("role") == "assistant":
        opening = str(history[0].get("content", ""))
        i = 1

    turn = 1
    while i < len(history):
        user_text = ""
        ai_text = ""

        if i < len(history) and history[i].get("role") == "user":
            user_text = str(history[i].get("content", ""))
            i += 1
        if i < len(history) and history[i].get("role") == "assistant":
            ai_text = str(history[i].get("content", ""))
            i += 1

        if user_text or ai_text:
            pairs.append((turn, user_text, ai_text))
            turn += 1

    return opening, pairs


def _turn_preview(user_text: str) -> str:
    normalized = " ".join(user_text.split())
    return normalized[:28] + ("..." if len(normalized) > 28 else "")


def _entry_label(text: str, modifier: str) -> None:
    st.markdown(
        f"<div class='entry-label entry-label--{modifier}'>{text}</div>",
        unsafe_allow_html=True,
    )


def _fold_label(text: str) -> None:
    st.markdown(f"<div class='folded-label'>{text}</div>", unsafe_allow_html=True)


def _avatar(role: str) -> str:
    return avatar_path(role)


def render_chat_history() -> None:
    """Display the story history as a numbered folio."""
    if "chat_fold_mode" not in st.session_state:
        st.session_state.chat_fold_mode = False

    opening, turn_pairs = _build_turn_pairs(list(st.session_state.get("history", [])))
    turn_label = "Opening"
    if turn_pairs:
        turn_label = "1 turn recorded" if len(turn_pairs) == 1 else f"{len(turn_pairs)} turns recorded"
    st.markdown(
        "<div class='folio-pane-heading'>"
        "<h2>The story</h2>"
        f"<span>{turn_label}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    chat_fold_mode = st.toggle(
        "Fold history by turn",
        value=bool(st.session_state.chat_fold_mode),
        help='When enabled, each turn is folded as "user input + system response" for easier long-session reading.',
    )
    st.session_state.chat_fold_mode = chat_fold_mode

    if not opening and not turn_pairs:
        st.markdown(
            "<p class='empty-note'>The first page is blank. Choose a branch or write a move to begin.</p>",
            unsafe_allow_html=True,
        )
        return

    if chat_fold_mode:
        if opening:
            with st.chat_message("assistant", avatar=_avatar("assistant")):
                _entry_label("Opening", "opening")
                st.markdown(opening)

        for turn, user_text, ai_text in turn_pairs:
            preview = _turn_preview(user_text)
            title = f"Turn {turn:02d} | {preview or '(empty input)'}"
            with st.expander(title, expanded=(turn == len(turn_pairs))):
                if user_text:
                    _fold_label("Your move")
                    st.markdown(user_text)
                if ai_text:
                    _fold_label("Story")
                    st.markdown(ai_text)
        return

    if opening:
        dropcap = " entry-label--dropcap" if opening.lstrip()[:1].isalpha() else ""
        with st.chat_message("assistant", avatar=_avatar("assistant")):
            st.markdown(
                f"<div class='entry-label entry-label--opening{dropcap}'>Opening</div>",
                unsafe_allow_html=True,
            )
            st.markdown(opening)

    for turn, user_text, ai_text in turn_pairs:
        if user_text:
            with st.chat_message("user", avatar=_avatar("user")):
                _entry_label(f"Turn {turn:02d} · Your move", "player")
                st.markdown(user_text)
        if ai_text:
            with st.chat_message("assistant", avatar=_avatar("assistant")):
                _entry_label(f"Turn {turn:02d} · Story", "story")
                st.markdown(ai_text)


def render_chat_input() -> None:
    """Show the inline chat input field and submit action."""
    user_input = st.chat_input(
        "Enter your action (e.g., investigate the runes in the ruins)…",
        disabled=st.session_state.processing,
    )
    if user_input:
        process_action(user_input)
