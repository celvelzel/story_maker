"""Chat history and input rendering for StoryWeaver."""

from __future__ import annotations

import logging
import time
from typing import Any

import streamlit as st

from src.engine.game_engine import GameEngine, TurnResult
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
                assistant_msg += "\n\n*⚠ World-consistency notes:*\n" + "\n".join(
                    f"- {c}" for c in result.conflicts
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
                "content": "⚠️ Failed to process this action due to an internal error. Please try again.",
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

    if history and history[0]["role"] == "assistant":
        opening = history[0]["content"]
        i = 1

    turn = 1
    while i < len(history):
        user_text = ""
        ai_text = ""

        if i < len(history) and history[i]["role"] == "user":
            user_text = history[i]["content"]
            i += 1
        if i < len(history) and history[i]["role"] == "assistant":
            ai_text = history[i]["content"]
            i += 1

        if user_text or ai_text:
            pairs.append((turn, user_text, ai_text))
            turn += 1

    return opening, pairs


def render_chat_history() -> None:
    """Display the chat message history."""
    if "chat_fold_mode" not in st.session_state:
        st.session_state.chat_fold_mode = False

    chat_fold_mode = st.toggle(
        "Fold history by turn",
        value=st.session_state.chat_fold_mode,
        help="When enabled, each turn is folded as \"user input + system response\" for easier long-session reading.",
    )
    st.session_state.chat_fold_mode = chat_fold_mode

    if chat_fold_mode:
        opening, turn_pairs = _build_turn_pairs(st.session_state.history)
        if opening:
            with st.chat_message("assistant"):
                st.markdown(opening)

        for turn, user_text, ai_text in turn_pairs:
            preview = user_text[:28] + ("..." if len(user_text) > 28 else "")
            title = f"Turn {turn} | {preview or '(empty input)'}"
            with st.expander(title, expanded=(turn == len(turn_pairs))):
                if user_text:
                    st.markdown("**You:**")
                    st.markdown(user_text)
                if ai_text:
                    st.markdown("**System:**")
                    st.markdown(ai_text)
    else:
        for msg in st.session_state.history:
            role = "user" if msg["role"] == "user" else "assistant"
            with st.chat_message(role):
                st.markdown(msg["content"])


def render_chat_input() -> None:
    """Show the chat input field and submit action."""
    user_input = st.chat_input(
        "Enter your action (e.g., investigate the runes in the ruins)…",
        disabled=st.session_state.processing,
    )
    if user_input:
        process_action(user_input)
