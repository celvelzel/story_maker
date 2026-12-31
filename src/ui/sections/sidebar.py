"""Sidebar and world-folio rendering for StoryWeaver."""

from __future__ import annotations

from datetime import datetime
import html
from pathlib import Path
import json

import streamlit as st
import streamlit.components.v1 as components

from config import settings
from src.engine.game_engine import GameEngine
from src.engine.runtime_session import RUNTIME_METADATA_FILENAMES
from src.ui.state_manager import runtime_save_dir


_WORLD_PANEL_HEIGHT = 760


_FOLIO_CSS = """
:root {
  --folio-paper: #FAF8F1;
  --folio-paper-2: #F3EFE3;
  --folio-paper-3: #FFFDF8;
  --folio-pine: #103F34;
  --folio-ink: #172F29;
  --folio-muted: #55645C;
  --folio-vermilion: #AD3925;
  --folio-rule: rgba(16,63,52,.18);
  --folio-rule-strong: rgba(16,63,52,.34);
  --folio-sans: 'Noto Sans SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', system-ui, sans-serif;
  --folio-serif: 'Noto Serif SC', 'Source Han Serif SC', 'Songti SC', 'STSong', 'SimSun', Georgia, 'Times New Roman', serif;
}

/* ── world folio panel (right column) ───────────────────── */
.folio-world-head {
  margin: 0 0 8px;
  padding: 0 0 12px;
  border-bottom: 1px solid var(--folio-rule);
  background: var(--folio-paper);
  color: var(--folio-ink);
  font-family: var(--folio-sans);
}
.folio-world-top {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px 14px;
}
.folio-world-title { display: flex; align-items: center; gap: 10px; min-width: 0; }
.folio-world-mark { width: 28px; height: 28px; flex: none; color: var(--folio-pine); }
header.folio-world-head h2.folio-world-heading {
  padding: 0;
  margin: 0;
  font-family: var(--folio-serif);
  font-size: clamp(1.4rem, 1.9vw, 1.75rem);
  font-weight: 600;
  line-height: 1.15;
  color: var(--folio-pine);
  letter-spacing: -.01em;
}
header.folio-world-head p.folio-world-sub {
  margin: 2px 0 0;
  color: var(--folio-muted);
  font-size: .78rem;
  line-height: 1.45;
}
.folio-world-meta { display: flex; flex-wrap: wrap; gap: 6px; }
.folio-pill {
  display: inline-flex;
  align-items: baseline;
  gap: 4px;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--folio-rule);
  background: var(--folio-paper-3);
  color: var(--folio-muted);
  font-size: .75rem;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.folio-pill b { color: var(--folio-ink); font-weight: 700; }
.folio-pill.is-turn {
  border-color: rgba(173,57,37,.38);
  background: rgba(173,57,37,.07);
  color: var(--folio-vermilion);
}
.folio-pill.is-turn b { color: var(--folio-vermilion); }
.folio-world-empty {
  margin: 0 0 8px;
  padding: 18px 14px;
  border: 1px dashed var(--folio-rule-strong);
  border-radius: 14px;
  background: var(--folio-paper-3);
  color: var(--folio-muted);
  font-family: var(--folio-sans);
  font-size: .85rem;
  line-height: 1.6;
}
.folio-world-empty b {
  display: block;
  margin-bottom: 3px;
  color: var(--folio-pine);
  font-family: var(--folio-serif);
  font-size: .98rem;
}
.folio-world-error {
  margin: 0 0 8px;
  padding: 12px 14px;
  border: 1px solid rgba(173,57,37,.42);
  border-radius: 14px;
  background: rgba(173,57,37,.06);
  color: var(--folio-ink);
  font-family: var(--folio-sans);
  font-size: .82rem;
  line-height: 1.55;
  overflow-wrap: anywhere;
}
.folio-world-error b { display: block; margin-bottom: 2px; color: var(--folio-vermilion); }

/* ── sidebar scoped folio styling ───────────────────────── */
section[data-testid="stSidebar"] {
  background: var(--folio-paper) !important;
  color: var(--folio-ink) !important;
  border-right: 1px solid var(--folio-rule) !important;
  font-family: var(--folio-sans);
}
section[data-testid="stSidebar"]::before { display: none !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { background: transparent !important; }
section[data-testid="stSidebar"] ::selection { background: var(--folio-pine); color: var(--folio-paper); }
section[data-testid="stSidebar"] * { caret-color: var(--folio-vermilion); }
section[data-testid="stSidebar"] *:focus-visible { outline-color: var(--folio-pine) !important; }
section[data-testid="stSidebar"] ::-webkit-scrollbar { width: 8px; height: 8px; }
section[data-testid="stSidebar"] ::-webkit-scrollbar-track { background: var(--folio-paper-2); }
section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb {
  background: rgba(16,63,52,.35);
  border-radius: 999px;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown strong,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] label p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: var(--folio-ink) !important;
  overflow-wrap: anywhere;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] .stCaption p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  color: var(--folio-muted) !important;
  overflow-wrap: anywhere;
}

.folio-section-head {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 12px 0 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--folio-rule);
}
.folio-section-head:first-child { margin-top: 0; }
.folio-section-icon {
  display: inline-flex;
  width: 17px;
  height: 17px;
  flex: none;
  color: var(--folio-pine);
}
.folio-section-icon svg { width: 17px; height: 17px; display: block; }
.folio-section-title {
  margin: 0;
  font-family: var(--folio-serif);
  font-size: 1rem;
  font-weight: 700;
  line-height: 1.3;
  color: var(--folio-pine);
  letter-spacing: .01em;
}
.folio-rule {
  border: none;
  height: 1px;
  margin: 14px 0;
  background: var(--folio-rule);
}

section[data-testid="stSidebar"] [data-testid="stMetric"] {
  min-width: 0;
  padding: 9px 10px !important;
  border: 1px solid var(--folio-rule) !important;
  border-radius: 12px !important;
  background: var(--folio-paper-2) !important;
  box-shadow: none !important;
  backdrop-filter: none !important;
}
section[data-testid="stSidebar"] [data-testid="stMetric"]:hover {
  transform: none !important;
  border-color: var(--folio-rule-strong) !important;
  background: var(--folio-paper-2) !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
  color: var(--folio-muted) !important;
  font-size: .72rem !important;
}
section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
  color: var(--folio-pine) !important;
  font-family: var(--folio-serif) !important;
  font-size: 1.25rem !important;
  font-weight: 700 !important;
  font-variant-numeric: tabular-nums;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] {
  margin-bottom: 8px;
  border: 1px solid var(--folio-rule) !important;
  border-radius: 12px !important;
  background: var(--folio-paper-3) !important;
  box-shadow: none !important;
  backdrop-filter: none !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"]:hover {
  transform: none !important;
  border-color: var(--folio-rule-strong) !important;
  background: var(--folio-paper-3) !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details { background: transparent !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
  color: var(--folio-ink) !important;
  font-weight: 600;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
  color: var(--folio-pine) !important;
  text-shadow: none !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p { color: inherit !important; }

section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] .stDownloadButton > button {
  border: 1px solid var(--folio-pine) !important;
  border-radius: 10px !important;
  background: var(--folio-pine) !important;
  color: var(--folio-paper) !important;
  font-family: var(--folio-sans) !important;
  font-weight: 600 !important;
  box-shadow: none !important;
  transition: background .16s ease, border-color .16s ease, color .16s ease;
}
section[data-testid="stSidebar"] .stButton > button p,
section[data-testid="stSidebar"] .stDownloadButton > button p,
section[data-testid="stSidebar"] .stButton > button span,
section[data-testid="stSidebar"] .stDownloadButton > button span {
  color: inherit !important;
}
section[data-testid="stSidebar"] .stButton > button:hover:not(:disabled),
section[data-testid="stSidebar"] .stDownloadButton > button:hover:not(:disabled) {
  transform: none !important;
  border-color: var(--folio-ink) !important;
  background: var(--folio-ink) !important;
  color: var(--folio-paper) !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] .stButton > button:disabled { opacity: .45 !important; cursor: not-allowed; }
section[data-testid="stSidebar"] .stButton > button:focus-visible,
section[data-testid="stSidebar"] .stDownloadButton > button:focus-visible {
  outline: 2px solid var(--folio-vermilion) !important;
  outline-offset: 2px !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] .stTextInput input,
section[data-testid="stSidebar"] .stTextArea textarea {
  border: 1px solid var(--folio-rule-strong) !important;
  border-radius: 9px !important;
  background: var(--folio-paper-3) !important;
  color: var(--folio-ink) !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within,
section[data-testid="stSidebar"] .stTextInput input:focus {
  border-color: var(--folio-pine) !important;
  box-shadow: 0 0 0 2px rgba(16,63,52,.12) !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] span { color: var(--folio-ink) !important; }
section[data-testid="stSidebar"] div[data-baseweb="select"] svg { color: var(--folio-muted) !important; }

section[data-testid="stSidebar"] .stProgress > div > div { background: rgba(16,63,52,.14) !important; }
section[data-testid="stSidebar"] .stProgress > div > div > div > div {
  border-radius: 999px !important;
  background: var(--folio-pine) !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] .stAlert {
  border: 1px solid var(--folio-rule) !important;
  border-radius: 10px !important;
  background: var(--folio-paper-2) !important;
  color: var(--folio-ink) !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] .stAlert p,
section[data-testid="stSidebar"] .stAlert span { color: var(--folio-ink) !important; }
section[data-testid="stSidebar"] .stLineChart {
  padding: 4px;
  border: 1px solid var(--folio-rule) !important;
  border-radius: 10px !important;
  background: var(--folio-paper-3) !important;
}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] > div {
  border: none !important;
  border-radius: 8px;
}

@media (max-width: 420px) {
  .folio-world-head { padding: 11px 11px 10px; }
  header.folio-world-head h2.folio-world-heading {
  padding: 0; font-size: 1.3rem; }
  .folio-world-mark { width: 24px; height: 24px; }
}
""".strip()


_SECTION_ICONS = {
    "dashboard": (
        '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="2.5" y="2.5" width="11" height="11" rx="2"/>'
        '<path d="M5 6h6M5 8.5h6M5 11h3.5"/></svg>'
    ),
    "trend": (
        '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M2.5 12.5l3.5-4 3 2.5 4.5-6"/>'
        '<circle cx="6" cy="8.5" r="1.1" fill="currentColor" stroke="none"/>'
        '<circle cx="13.5" cy="5" r="1.1" fill="currentColor" stroke="none"/></svg>'
    ),
    "settings": (
        '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M3 4.5h10M3 8h10M3 11.5h10"/>'
        '<circle cx="6" cy="4.5" r="1.5" fill="#FAF8F1"/>'
        '<circle cx="10" cy="8" r="1.5" fill="#FAF8F1"/>'
        '<circle cx="7" cy="11.5" r="1.5" fill="#FAF8F1"/></svg>'
    ),
}

_WORLD_MARK_SVG = (
    '<svg class="folio-world-mark" viewBox="0 0 28 28" aria-hidden="true">'
    '<path d="M7 22V10.5M7 14h6.5v-4M13.5 14v7M13.5 17h7" fill="none" stroke="currentColor" '
    'stroke-width="1.5" stroke-linecap="round"/>'
    '<circle cx="7" cy="23" r="2.2" fill="currentColor"/>'
    '<circle cx="7" cy="7" r="2.2" fill="#AD3925"/>'
    '<circle cx="13.5" cy="10.5" r="2.2" fill="currentColor"/>'
    '<circle cx="20.5" cy="17" r="2.2" fill="currentColor"/>'
    '</svg>'
)


def _inject_folio_css() -> None:
    """Inject the folio palette scoped to the sidebar and world panel."""
    st.markdown(f"<style>{_FOLIO_CSS}</style>", unsafe_allow_html=True)


def _folio_section_heading(title: str, icon_key: str) -> str:
    """Render one sidebar section heading with an authored line icon."""
    icon = _SECTION_ICONS.get(icon_key, "")
    return (
        "<div class='folio-section-head'>"
        f"<span class='folio-section-icon'>{icon}</span>"
        f"<h3 class='folio-section-title'>{html.escape(title)}</h3>"
        "</div>"
    )


def _story_turn_count() -> int:
    return sum(1 for m in st.session_state.history if m["role"] == "user")


def _actual_turn(engine: GameEngine | None) -> int | None:
    """Return the real story turn number, or ``None`` before a game starts."""
    if engine is None:
        return None
    state = getattr(engine, "state", None)
    turn_id = getattr(state, "turn_id", None)
    if isinstance(turn_id, int) and turn_id >= 0:
        return turn_id
    try:
        return _story_turn_count()
    except (AttributeError, KeyError, TypeError):
        return 0


def _world_counts(engine: GameEngine | None) -> tuple[int, int]:
    """Return recorded entity and relation counts for the header chips."""
    if engine is None:
        return 0, 0
    try:
        entity_count = len(getattr(engine, "kg_entity_names", []))
    except (AttributeError, TypeError):
        entity_count = 0
    try:
        kg = getattr(engine, "kg", None)
        relation_count = int(getattr(kg, "num_edges", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        relation_count = 0
    return entity_count, relation_count


def _world_panel_header(turn: int | None, entity_count: int, relation_count: int) -> str:
    """Build the folio header with the real turn and recorded counts."""
    if turn is None:
        turn_pill = "<span class='folio-pill is-turn'>尚未开局</span>"
    else:
        turn_pill = f"<span class='folio-pill is-turn'>第 <b>{turn}</b> 回合</span>"
    return (
        "<header class='folio-world-head'>"
        "<div class='folio-world-top'>"
        f"<div class='folio-world-title'>{_WORLD_MARK_SVG}<div>"
        "<h2 class='folio-world-heading'>世界谱系</h2>"
        "<p class='folio-world-sub'>已记录的世界状态与回合变化 · 点选下方时间轴回看每个回合</p>"
        "</div></div>"
        f"<div class='folio-world-meta'>{turn_pill}"
        f"<span class='folio-pill'><b>{entity_count}</b> 实体</span>"
        f"<span class='folio-pill'><b>{relation_count}</b> 关系</span>"
        "</div></div></header>"
    )


def _list_save_slots(save_dir: Path) -> list[dict[str, str]]:
    """Scan save directory and return sorted save-slot metadata for UI."""
    slots: list[dict[str, str]] = []
    if not save_dir.exists():
        return slots

    for file in save_dir.glob("*.json"):
        if file.name in RUNTIME_METADATA_FILENAMES:
            continue

        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        if not isinstance(data, dict):
            continue

        state = data.get("state", {}) if isinstance(data.get("state"), dict) else {}
        try:
            turn_id = int(state.get("turn_id", 0))
        except (TypeError, ValueError):
            turn_id = 0
        genre = str(data.get("genre", state.get("genre", "unknown")))
        save_title = str(data.get("save_title", "")).strip() or "Untitled Snapshot"
        mtime = file.stat().st_mtime
        updated_at = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")

        label = f"{save_title} | {genre} · Turn {turn_id} · {updated_at}"
        slots.append(
            {
                "label": label,
                "path": str(file),
                "filename": file.name,
                "mtime": str(mtime),
            }
        )

    slots.sort(key=lambda item: float(item.get("mtime", "0")), reverse=True)
    return slots


def _restore_from_save_file(filepath: str) -> tuple[bool, str]:
    """Load selected save file into current Streamlit session state."""
    path = Path(filepath)
    if not path.exists():
        return False, f"Save file not found: {path.name}"

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        return False, f"Failed to read save file: {exc}"

    if not isinstance(data, dict):
        return False, "Invalid save format."

    state_data = data.get("state", {}) if isinstance(data.get("state"), dict) else {}
    saved_genre = str(data.get("genre", state_data.get("genre", "fantasy"))) or "fantasy"

    try:
        intent_model_path_raw = st.session_state.intent_model_path or ""
        intent_model_path = intent_model_path_raw.strip() or None
        engine = GameEngine(
            genre=saved_genre,
            intent_model_path=intent_model_path,
            conflict_resolution=str(data.get("conflict_resolution", settings.KG_CONFLICT_RESOLUTION)),
            extraction_mode=str(data.get("extraction_mode", settings.KG_EXTRACTION_MODE)),
            importance_mode=str(data.get("importance_mode", settings.KG_IMPORTANCE_MODE)),
            summary_mode=str(data.get("summary_mode", settings.KG_SUMMARY_MODE)),
        )
        engine.load_game(str(path))

        restored_history: list[dict[str, str]] = []
        for item in engine.state.story_history:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip()
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            if role == "player":
                restored_history.append({"role": "user", "content": text})
            elif role == "narrator":
                restored_history.append({"role": "assistant", "content": text})

        last_story = ""
        for item in reversed(engine.state.story_history):
            if isinstance(item, dict) and item.get("role") == "narrator":
                last_story = str(item.get("text", "")).strip()
                if last_story:
                    break

        options = engine.regenerate_options(last_story)
        kg_html = engine.render_graph_html()

        st.session_state.engine = engine
        st.session_state.genre_input = saved_genre
        st.session_state.archive_filename = path.name
        st.session_state.pop("paused_engine", None)
        st.session_state.history = restored_history
        st.session_state.kg_html = kg_html
        st.session_state.options = options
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
        st.session_state.kg_conflict_resolution = engine.conflict_resolution
        st.session_state.kg_extraction_mode = engine.extraction_mode
        st.session_state.kg_importance_mode = engine.importance_mode
        st.session_state.kg_summary_mode = engine.summary_mode

    except Exception as exc:
        return False, f"Failed to load save: {exc}"

    return True, f"Loaded save: {path.name}"


def render_world_panel() -> None:
    """Render the single world-genealogy panel with cache and fallback."""
    _inject_folio_css()
    engine: GameEngine | None = st.session_state.get("engine")
    kg_html = str(st.session_state.get("kg_html", "") or "")
    turn = _actual_turn(engine)
    entity_count, relation_count = _world_counts(engine)

    st.markdown(
        _world_panel_header(turn, entity_count, relation_count),
        unsafe_allow_html=True,
    )

    if kg_html:
        components.html(kg_html, height=_WORLD_PANEL_HEIGHT, scrolling=True)
        return

    if engine is None:
        st.markdown(
            "<div class='folio-world-empty'><b>世界谱系尚未展开</b>"
            "开始一局游戏后，这里会按回合记录人物、地点、物品、生物、事件与关系。</div>",
            unsafe_allow_html=True,
        )
        return

    with st.spinner("正在生成世界谱系…"):
        try:
            rendered = engine.render_graph_html()
        except Exception as exc:
            st.markdown(
                "<div class='folio-world-error'><b>世界谱系暂时无法生成</b>"
                f"请稍后重试，或在下一回合后再次查看。错误：{html.escape(str(exc))}</div>",
                unsafe_allow_html=True,
            )
            return

    if not rendered:
        st.markdown(
            "<div class='folio-world-empty'><b>世界谱系暂时没有内容</b>"
            "图谱尚未记录到实体；在故事里行动后再回来看看。</div>",
            unsafe_allow_html=True,
        )
        return

    st.session_state.kg_html = rendered
    components.html(rendered, height=_WORLD_PANEL_HEIGHT, scrolling=True)


def render_sidebar() -> None:
    _inject_folio_css()
    with st.sidebar:
        if st.session_state.get("engine") is not None and st.button(
            "New Game", key="new_game", width="stretch", disabled=st.session_state.processing
        ):
            st.session_state.paused_engine = st.session_state.engine
            st.session_state.engine = None
            st.rerun()
        st.markdown(
            _folio_section_heading("Dashboard", "dashboard"),
            unsafe_allow_html=True,
        )
        turn_count = _story_turn_count()
        engine: GameEngine | None = st.session_state.engine

        try:
            entity_count = len(getattr(engine, "kg_entity_names", [])) if engine else 0
        except (AttributeError, TypeError):
            entity_count = 0
        try:
            conflict_total = sum(getattr(engine, "turn_conflict_counts", [])) if engine else 0
        except (AttributeError, TypeError):
            conflict_total = 0

        c1, c2, c3 = st.columns(3)
        c1.metric("Turns", turn_count)
        c2.metric("Entities", entity_count)
        c3.metric("Conflicts", conflict_total)

        if engine:
            try:
                conflict_resolution = getattr(engine, "conflict_resolution", "unknown")
                extraction_mode = getattr(engine, "extraction_mode", "unknown")
                summary_mode = getattr(engine, "summary_mode", "unknown")
                importance_mode = getattr(engine, "importance_mode", "unknown")
                st.caption(
                    f"Strategy: {conflict_resolution} | {extraction_mode} | "
                    f"{summary_mode} | {importance_mode}"
                )
            except (AttributeError, TypeError):
                st.caption("Strategy: loading...")

        st.markdown("<hr class='folio-rule'>", unsafe_allow_html=True)

        with st.expander("NLU Parsing Details", expanded=False):
            nlu = st.session_state.nlu_debug
            if nlu:
                st.markdown(f"**Resolved Input:** {nlu.get('resolved_input', '')}")
                st.markdown(
                    f"**Intent:** {nlu.get('intent', '?')}  "
                    f"(confidence {nlu.get('confidence', 0):.2f})"
                )
                st.markdown(f"**Backend:** {nlu.get('intent_backend', 'rule_fallback')}")
                st.markdown(f"**Model Loaded:** {nlu.get('intent_model_loaded', False)}")
                st.markdown(f"**Entities:** {nlu.get('entities', [])}")
            else:
                st.caption("NLU parsing details will appear after each action")

        st.markdown(
            _folio_section_heading("Consistency Trend", "trend"),
            unsafe_allow_html=True,
        )
        if st.session_state.consistency_history:
            recent = st.session_state.consistency_history[-5:]
            offset = max(0, len(st.session_state.consistency_history) - 5)
            for i, score in enumerate(recent):
                st.progress(max(0.0, min(1.0, score)), text=f"Turn {offset + i + 1}: {score:.2f}")
            st.line_chart(st.session_state.consistency_history, height=120, use_container_width=True)
        else:
            st.caption("Consistency scores appear after the first action")

        st.markdown(
            _folio_section_heading("Settings", "settings"),
            unsafe_allow_html=True,
        )
        with st.expander("Save / Load", expanded=False):
            save_slots = _list_save_slots(runtime_save_dir())
            if save_slots:
                selected_idx = st.selectbox(
                    "Choose a save slot",
                    options=list(range(len(save_slots))),
                    format_func=lambda i: save_slots[i]["label"],
                    help="Snapshot title is generated by LLM during periodic turn snapshots.",
                )
                st.caption(f"Available saves: {len(save_slots)}")
                if st.button("Load Selected Save", width="stretch", disabled=st.session_state.processing):
                    with st.spinner("Loading selected save..."):
                        ok, message = _restore_from_save_file(save_slots[selected_idx]["path"])
                    if ok:
                        st.rerun()
                    else:
                        st.error(message)
            else:
                st.caption("No save files found yet. Play a few turns to generate snapshots.")

        with st.expander("KG Strategy Settings", expanded=False):
            st.caption('Strategy changes take effect after the next "Start New Game".')

            st.session_state.kg_conflict_resolution = st.selectbox(
                "Conflict resolution strategy",
                ["llm_arbitrate", "keep_latest"],
                index=0 if st.session_state.kg_conflict_resolution == "llm_arbitrate" else 1,
                help=(
                    "llm_arbitrate: LLM decides which information to keep (best quality)\n"
                    "keep_latest: Keep the most recently updated information (no LLM call required)"
                ),
            )

            st.session_state.kg_extraction_mode = st.selectbox(
                "Entity extraction mode",
                ["dual_extract", "story_only"],
                index=0 if st.session_state.kg_extraction_mode == "dual_extract" else 1,
                help=(
                    "dual_extract: Extract from both player input and story text for fuller context\n"
                    "story_only: Extract only from story text (backward compatible)"
                ),
            )

            st.session_state.kg_summary_mode = st.selectbox(
                "KG summary format",
                ["layered", "flat"],
                index=0 if st.session_state.kg_summary_mode == "layered" else 1,
                help=(
                    "layered: Group by importance (core/secondary/background), with descriptions and timeline\n"
                    "flat: Simple list format (backward compatible)"
                ),
            )

            st.session_state.kg_importance_mode = st.selectbox(
                "Entity pruning strategy",
                ["composite", "degree_only"],
                index=0 if st.session_state.kg_importance_mode == "composite" else 1,
                help=(
                    "composite: Score by degree + recency + mention_count\n"
                    "degree_only: Degree-only pruning (backward compatible)"
                ),
            )

        st.markdown("<hr class='folio-rule'>", unsafe_allow_html=True)

        if st.session_state.history:
            full_story = "\n\n".join(
                f"{'[Player]' if m['role'] == 'user' else '[Story]'}: {m['content']}"
                for m in st.session_state.history
            )
            st.download_button(
                "Download Full Story",
                full_story,
                file_name="full_story.txt",
                mime="text/plain",
                use_container_width=True,
            )


__all__ = ["render_sidebar", "render_world_panel"]
