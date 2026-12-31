"""Self-contained HTML, CSS and JavaScript templates for the world folio.

The graph viewer is a warm-paper genealogy folio: warm ivory surface, deep pine
ink, vermilion markers, hairline rules, serif narrative and sans controls.
Everything is inlined so the page works offline inside a Streamlit iframe.
"""
from __future__ import annotations

_STATIC_CSS = """
:root {
  --paper: #FAF8F1;
  --paper-2: #F3EFE3;
  --paper-3: #FFFDF8;
  --pine: #103F34;
  --ink: #172F29;
  --muted: #55645C;
  --vermilion: #AD3925;
  --rule: rgba(16,63,52,.18);
  --rule-strong: rgba(16,63,52,.34);
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
       font-family: 'Noto Sans SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', system-ui, sans-serif;
       font-size: 13px; line-height: 1.55; }
::selection { background: var(--pine); color: var(--paper); }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--paper-2); }
::-webkit-scrollbar-thumb { background: rgba(16,63,52,.35); border-radius: 999px; }
.kgs { padding: 14px 14px 24px; max-width: 100%; }
.kgs-head { padding-bottom: 10px; margin-bottom: 14px; border-bottom: 1px solid var(--rule); }
.kgs-head h1 { margin: 0; font-family: 'Noto Serif SC', 'Source Han Serif SC', 'Songti SC', 'STSong', 'SimSun', Georgia, serif;
               font-size: 18px; color: var(--pine); }
.kgs-head p { margin: 2px 0 0; color: var(--muted); font-size: 11.5px; }
.kgs-chip { display: inline-block; margin-top: 8px; padding: 3px 9px; border-radius: 999px;
            font-size: 11px; color: var(--muted); background: var(--paper-3);
            border: 1px solid var(--rule); font-variant-numeric: tabular-nums; }
.kgs-section { margin-bottom: 18px; }
.kgs-section h3 { font-size: 12px; letter-spacing: .04em; color: var(--pine); margin: 0 0 8px;
                  display: flex; align-items: center; gap: 7px; }
.kgs-shape { width: 9px; height: 9px; display: inline-block; flex: none; }
.kgs-shape[data-shape="dot"] { border-radius: 50%; }
.kgs-shape[data-shape="triangle"] { clip-path: polygon(50% 0, 100% 100%, 0 100%); }
.kgs-shape[data-shape="diamond"] { clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%); }
.kgs-shape[data-shape="star"] { clip-path: polygon(50% 0, 61% 35%, 98% 35%, 68% 57%, 79% 91%, 50% 70%, 21% 91%, 32% 57%, 2% 35%, 39% 35%); }
.kgs-shape[data-shape="square"] { border-radius: 2px; }
.kgs-shape[data-shape="triangleDown"] { clip-path: polygon(0 0, 100% 0, 50% 100%); }
.kgs-count { color: var(--muted); font-size: 11px; font-weight: 400; }
.kgs-list { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
.kgs-card { display: grid; gap: 4px; padding: 9px 10px; border-radius: 11px;
            background: var(--paper-3); border: 1px solid var(--rule); }
.kgs-name { display: flex; align-items: center; gap: 6px; color: var(--ink); font-weight: 700;
            font-family: 'Noto Serif SC', 'Songti SC', 'SimSun', Georgia, serif; overflow-wrap: anywhere; }
.kgs-meta { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.kgs-desc { color: var(--ink); font-size: 12px; overflow-wrap: anywhere; }
.kgs-history { list-style: none; margin: 4px 0 0; padding: 6px 0 0; border-top: 1px solid var(--rule);
               display: grid; gap: 3px; font-size: 11px; color: var(--ink); }
.kgs-history span { color: var(--vermilion); font-weight: 700; margin-right: 6px; }
.kgs-turn { padding: 8px 10px; border-radius: 11px; border: 1px solid var(--rule); background: var(--paper-3);
            margin-bottom: 7px; }
.kgs-turn h4 { margin: 0 0 5px; font-size: 12px; color: var(--pine); font-variant-numeric: tabular-nums; }
.kgs-turn ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 4px; }
.kgs-turn li { font-size: 11.5px; overflow-wrap: anywhere; }
.kgs-change-tag { display: inline-block; margin-right: 6px; padding: 1px 6px; border-radius: 6px;
                  border: 1px solid var(--rule); color: var(--pine); background: var(--paper); font-size: 10.5px; }
.kgs-change-tag.is-new { color: var(--vermilion); border-color: rgba(173,57,37,.4); }
.kgs-change-type { color: var(--muted); font-size: 10.5px; margin-left: 6px; }
.kgs-table-wrap { width: 100%; overflow-x: auto; }
.kgs-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.kgs-table th { text-align: left; color: var(--muted); font-weight: 500;
                border-bottom: 1px solid var(--rule-strong); padding: 6px 8px; white-space: nowrap; }
.kgs-table td { padding: 6px 8px; border-bottom: 1px solid var(--rule); color: var(--ink);
                overflow-wrap: anywhere; }
.kgs-rel-code { color: var(--muted); font-size: 10.5px; }
.kgs-empty { color: var(--muted); }
@media (max-width: 420px) {
  .kgs { padding: 10px 10px 18px; }
  .kgs-table th, .kgs-table td { padding: 5px 6px; }
}
""".strip()


_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>世界谱系 · StoryWeaver</title>
<style>
:root {
  --paper: #FAF8F1;
  --paper-2: #F3EFE3;
  --paper-3: #FFFDF8;
  --pine: #103F34;
  --ink: #172F29;
  --muted: #55645C;
  --vermilion: #AD3925;
  --rule: rgba(16,63,52,.18);
  --rule-strong: rgba(16,63,52,.34);
  --sans: 'Noto Sans SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', system-ui, sans-serif;
  --serif: 'Noto Serif SC', 'Source Han Serif SC', 'Songti SC', 'STSong', 'SimSun', Georgia, 'Times New Roman', serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; min-height: 100%; }
body {
  background: var(--paper);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 13px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
::selection { background: var(--pine); color: var(--paper); }
* { caret-color: var(--vermilion); }
button, input { font: inherit; }
button:focus-visible, input:focus-visible {
  outline: 2px solid var(--pine);
  outline-offset: 2px;
}
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--paper-2); }
::-webkit-scrollbar-thumb {
  background: rgba(16,63,52,.35);
  border-radius: 999px;
  border: 2px solid var(--paper-2);
}
::-webkit-scrollbar-thumb:hover { background: rgba(16,63,52,.55); }

.kgv { padding: 14px 14px 18px; min-width: 0; }

/* ── meta bar ───────────────────────────────────────────── */
.kgv-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 12px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--rule);
}
.kgv-stats { display: flex; flex-wrap: wrap; gap: 6px; }
.kgv-legend {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--muted);
  font-size: 10.5px;
  line-height: 1.4;
}
.kgv-legend-ring {
  flex: none;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  border: 2px solid var(--vermilion);
  background: var(--paper-3);
}
.kgv-chip {
  display: inline-flex;
  align-items: baseline;
  gap: 4px;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--rule);
  background: var(--paper-3);
  color: var(--muted);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.kgv-chip b { color: var(--ink); font-weight: 700; }

/* ── toolbar ────────────────────────────────────────────── */
.kgv-toolbar { display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 0 6px; }
.kgv-search-wrap { position: relative; flex: 1 1 140px; min-width: 0; }
.kgv-search {
  width: 100%;
  padding: 7px 10px;
  border-radius: 9px;
  border: 1px solid var(--rule-strong);
  background: var(--paper-3);
  color: var(--ink);
  font-size: 12.5px;
}
.kgv-search::placeholder { color: var(--muted); opacity: 1; }
.kgv-search:focus {
  border-color: var(--pine);
  box-shadow: 0 0 0 2px rgba(16,63,52,.12);
  outline: none;
}
.kgv-search:disabled { background: var(--paper-2); cursor: not-allowed; opacity: .6; }
.kgv-btn {
  flex: none;
  padding: 6px 10px;
  border-radius: 9px;
  border: 1px solid var(--rule-strong);
  background: var(--paper-3);
  color: var(--ink);
  font-size: 11.5px;
  cursor: pointer;
  transition: background .16s ease, border-color .16s ease, color .16s ease;
}
.kgv-btn:hover:not(:disabled) { border-color: var(--pine); background: #EEF3ED; }
.kgv-btn.is-on { background: var(--pine); border-color: var(--pine); color: var(--paper); }
.kgv-btn.is-on:hover:not(:disabled) { background: var(--ink); border-color: var(--ink); }
.kgv-btn:active:not(:disabled) { transform: translateY(1px); }
.kgv-btn:disabled { opacity: .45; cursor: not-allowed; }

/* ── type legend / filters ──────────────────────────────── */
.kgv-types { display: flex; flex-wrap: wrap; gap: 6px; padding-bottom: 8px; }
.kgv-type {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 9px;
  border-radius: 999px;
  border: 1px solid var(--c-line);
  background: var(--c-soft);
  color: var(--c-ink);
  font-size: 11.5px;
  cursor: pointer;
  transition: background .16s ease, border-color .16s ease, color .16s ease;
}
.kgv-type:hover { background: var(--paper-3); border-color: var(--c); }
.kgv-type.is-off {
  background: transparent;
  border-style: dashed;
  border-color: var(--rule-strong);
  color: var(--muted);
}
.kgv-type.is-off .kgv-shape { background: var(--muted) !important; }
.kgv-type b { font-weight: 700; font-variant-numeric: tabular-nums; }
.kgv-shape { flex: none; width: 9px; height: 9px; background: var(--c); }
.kgv-shape[data-shape="dot"] { border-radius: 50%; }
.kgv-shape[data-shape="triangle"] { clip-path: polygon(50% 0, 100% 100%, 0 100%); }
.kgv-shape[data-shape="diamond"] { clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%); }
.kgv-shape[data-shape="star"] { clip-path: polygon(50% 0, 61% 35%, 98% 35%, 68% 57%, 79% 91%, 50% 70%, 21% 91%, 32% 57%, 2% 35%, 39% 35%); }
.kgv-shape[data-shape="square"] { border-radius: 2px; }
.kgv-shape[data-shape="triangleDown"] { clip-path: polygon(0 0, 100% 0, 50% 100%); }

/* ── stage ──────────────────────────────────────────────── */
.kgv-stage {
  position: relative;
  height: clamp(300px, 46vh, 410px);
  min-height: 280px;
  border: 1px solid var(--rule-strong);
  border-radius: 14px;
  background: var(--paper-2);
  overflow: hidden;
}
#kgv-network { position: absolute; inset: 0; }
.kgv-empty {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 24px 18px;
  text-align: center;
  color: var(--muted);
  font-size: 12.5px;
  pointer-events: none;
}
.kgv-empty b { color: var(--pine); font-family: var(--serif); font-size: 14px; }
.kgv-empty.is-hidden { display: none; }

/* ── timeline ───────────────────────────────────────────── */
.kgv-timeline {
  margin-top: 10px;
  padding: 10px 12px 12px;
  border: 1px solid var(--rule);
  border-radius: 14px;
  background: var(--paper-3);
}
.kgv-timeline.is-hidden { display: none; }
.kgv-tl-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 10px;
}
.kgv-tl-title {
  margin: 0;
  font-family: var(--serif);
  font-size: 14px;
  font-weight: 700;
  color: var(--pine);
}
.kgv-tl-readout {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px 8px;
  color: var(--muted);
  font-size: 11.5px;
  font-variant-numeric: tabular-nums;
}
.kgv-tl-readout b { color: var(--ink); }
.kgv-tl-summary { color: var(--muted); }
.kgv-btn-latest {
  padding: 3px 8px;
  border-radius: 999px;
  border: 1px solid var(--rule-strong);
  background: transparent;
  color: var(--pine);
  font-size: 11px;
  cursor: pointer;
}
.kgv-btn-latest:hover:not(:disabled) { background: var(--pine); color: var(--paper); }
.kgv-btn-latest:disabled { opacity: .45; cursor: default; }
.kgv-turns {
  display: flex;
  flex-wrap: nowrap;
  gap: 6px;
  margin-top: 8px;
  padding: 2px 2px 6px;
  overflow-x: auto;
  overflow-y: hidden;
  scrollbar-width: thin;
}
.kgv-turn {
  flex: 0 0 auto;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  min-width: 44px;
  padding: 5px 9px;
  border-radius: 9px;
  border: 1px solid var(--rule-strong);
  background: var(--paper);
  color: var(--ink);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  cursor: pointer;
  white-space: nowrap;
}
.kgv-turn:hover { border-color: var(--pine); background: #EEF3ED; }
.kgv-turn.is-active { background: var(--pine); border-color: var(--pine); color: var(--paper); }
.kgv-turn-dots { display: inline-flex; gap: 2px; }
.kgv-dot { width: 4px; height: 4px; border-radius: 50%; background: var(--vermilion); }
.kgv-dot.is-rel { background: var(--pine); }
.kgv-dot.is-state { background: var(--ink); opacity: .55; }
.kgv-turn.is-active .kgv-dot { background: var(--paper); opacity: .9; }
.kgv-tl-range {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 6px;
  color: var(--muted);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
.kgv-tl-range input[type=range] { flex: 1; min-width: 0; margin: 0; accent-color: var(--pine); }

/* ── grounded turn changes ──────────────────────────────── */
.kgv-changes {
  display: grid;
  gap: 8px;
  margin-top: 8px;
  padding-top: 9px;
  border-top: 1px solid var(--rule);
  animation: folio-in .28s cubic-bezier(.16,1,.3,1);
}
.kgv-change-group { display: grid; gap: 4px; }
.kgv-change-label { margin: 0; color: var(--muted); font-size: 11px; letter-spacing: .04em; }
.kgv-change-list { display: flex; flex-wrap: wrap; gap: 5px; }
.kgv-change-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 100%;
  padding: 3px 8px;
  border-radius: 8px;
  border: 1px solid var(--rule);
  background: var(--paper);
  color: var(--ink);
  font-size: 11.5px;
  text-align: left;
  overflow-wrap: anywhere;
}
button.kgv-change-chip { cursor: pointer; }
button.kgv-change-chip:hover { border-color: var(--pine); background: #EEF3ED; }
.kgv-change-chip.is-new { border-color: rgba(173,57,37,.42); background: rgba(173,57,37,.07); }
.kgv-change-chip b { font-weight: 700; }
.kgv-change-empty { margin: 0; color: var(--muted); font-size: 11.5px; }
.kgv-change-foot { margin: 0; color: var(--muted); font-size: 10.5px; line-height: 1.5; }

/* ── detail card ────────────────────────────────────────── */
.kgv-detail {
  margin-top: 10px;
  padding: 12px 13px 13px;
  border: 1px solid var(--rule-strong);
  border-radius: 14px;
  background: var(--paper-3);
  animation: folio-in .28s cubic-bezier(.16,1,.3,1);
}
.kgv-detail.is-hidden { display: none; }
.kgd-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
.kgd-name {
  margin: 0;
  font-family: var(--serif);
  font-size: 17px;
  font-weight: 700;
  line-height: 1.3;
  color: var(--pine);
  overflow-wrap: anywhere;
}
.kgd-close {
  flex: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  padding: 0;
  border-radius: 8px;
  border: 1px solid var(--rule-strong);
  background: var(--paper);
  color: var(--muted);
  cursor: pointer;
}
.kgd-close:hover { color: var(--vermilion); border-color: var(--vermilion); }
.kgd-close svg { width: 14px; height: 14px; }
.kgd-badges { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.kgd-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--rule);
  background: var(--paper-2);
  color: var(--ink);
  font-size: 11px;
  overflow-wrap: anywhere;
}
.kgd-importance { display: flex; align-items: center; gap: 9px; margin-top: 10px; }
.kgd-importance-label { flex: none; color: var(--muted); font-size: 11px; }
.kgd-bar { flex: 1; height: 5px; border-radius: 999px; background: rgba(16,63,52,.14); overflow: hidden; }
.kgd-bar i { display: block; height: 100%; border-radius: 999px; }
.kgd-importance-value { color: var(--ink); font-size: 11px; font-variant-numeric: tabular-nums; }
.kgd-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; margin-top: 10px; }
.kgd-cell {
  min-width: 0;
  padding: 6px 8px;
  border-radius: 9px;
  border: 1px solid var(--rule);
  background: var(--paper);
}
.kgd-cell span { display: block; font-size: 10.5px; color: var(--muted); }
.kgd-cell b { display: block; font-size: 12.5px; color: var(--ink); font-weight: 600; overflow-wrap: anywhere; }
.kgd-section { margin-top: 11px; }
.kgd-section h4 { margin: 0 0 5px; font-size: 11px; font-weight: 700; letter-spacing: .05em; color: var(--muted); }
.kgd-desc { color: var(--ink); line-height: 1.65; font-size: 12.5px; font-family: var(--serif); overflow-wrap: anywhere; }
.kgd-history { display: grid; gap: 5px; }
.kgd-history-item {
  padding: 6px 8px;
  border-radius: 9px;
  border: 1px solid var(--rule);
  background: var(--paper);
  font-size: 11.5px;
  overflow-wrap: anywhere;
}
.kgd-history-turn { color: var(--vermilion); font-weight: 700; font-variant-numeric: tabular-nums; margin-right: 6px; }
.kgd-rel {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  width: 100%;
  text-align: left;
  cursor: pointer;
  padding: 6px 8px;
  margin-bottom: 4px;
  border-radius: 9px;
  border: 1px solid var(--rule);
  background: var(--paper);
  color: var(--ink);
  font-size: 12px;
  overflow-wrap: anywhere;
}
.kgd-rel:hover { border-color: var(--pine); background: #EEF3ED; }
.kgd-rel-rel { flex: none; font-weight: 700; }
.kgd-rel-arrow { flex: none; color: var(--muted); display: inline-flex; align-items: center; }
.kgd-rel-arrow svg { width: 12px; height: 12px; }
.kgd-rel-name { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.kgd-rel-turn { flex: none; font-size: 10.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.kgd-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 11px; }
.kgd-actions button {
  flex: 1 1 110px;
  padding: 6px 8px;
  border-radius: 9px;
  border: 1px solid var(--rule-strong);
  background: var(--paper);
  color: var(--ink);
  font-size: 11.5px;
  cursor: pointer;
}
.kgd-actions button:hover { background: var(--pine); border-color: var(--pine); color: var(--paper); }

/* ── vis tooltip ────────────────────────────────────────── */
.vis-tooltip {
  background: var(--paper-3) !important;
  border: 0 !important;
  border-radius: 10px !important;
  padding: 9px 11px !important;
  color: var(--ink) !important;
  font-family: var(--sans) !important;
  font-size: 12px !important;
  box-shadow: 0 10px 28px rgba(23,47,41,.16) !important;
  max-width: 260px !important;
}
.kgt-title { color: var(--pine); font-weight: 700; font-size: 13px; font-family: var(--serif); }
.kgt-type { display: flex; align-items: center; gap: 5px; color: var(--muted); font-size: 11px; margin: 2px 0 6px; }
.kgt-type i { width: 8px; height: 8px; border-radius: 50%; }
.kgt-row { display: flex; justify-content: space-between; gap: 12px; font-size: 11.5px; padding: 1px 0; }
.kgt-row span { color: var(--muted); }
.kgt-row b { color: var(--ink); font-weight: 600; text-align: right; }
.kgt-desc { margin-top: 5px; color: var(--ink); line-height: 1.45; font-size: 11.5px; overflow-wrap: anywhere; }
.kgt-status { margin-top: 5px; border-top: 1px solid var(--rule); padding-top: 4px; }

@keyframes folio-in {
  from { opacity: 0; transform: translateY(6px); filter: blur(2px); }
  to { opacity: 1; transform: translateY(0); filter: blur(0); }
}
@media (max-width: 420px) {
  .kgv { padding: 10px 10px 14px; }
  .kgv-head { gap: 8px; }
  .kgv-stage { height: 300px; min-height: 280px; }
  .kgv-toolbar .kgv-btn { flex: 1 1 auto; }
}
@media (prefers-reduced-motion: reduce) {
  .kgv-detail, .kgv-changes { animation: none; }
  * { transition: none !important; }
}
</style>
</head>
<body>
<div class="kgv">
  <header class="kgv-head">
    <div class="kgv-stats" id="kgv-stats"></div>
    <div class="kgv-legend">
      <span class="kgv-legend-ring" aria-hidden="true"></span>
      <span>朱红描边 = 当前回看回合新增的实体</span>
    </div>
  </header>
  <div class="kgv-toolbar">
    <div class="kgv-search-wrap">
      <input id="kgv-search" class="kgv-search" type="search" placeholder="搜索实体…" autocomplete="off" aria-label="搜索实体">
    </div>
    <button id="kgv-btn-labels" class="kgv-btn is-on" type="button" aria-pressed="true" title="显示或隐藏节点标签">标签</button>
    <button id="kgv-btn-rel" class="kgv-btn is-on" type="button" aria-pressed="true" title="显示或隐藏关系标签">关系</button>
    <button id="kgv-btn-physics" class="kgv-btn is-on" type="button" aria-pressed="true" title="开启或关闭物理布局">布局</button>
    <button id="kgv-btn-fit" class="kgv-btn" type="button" title="重置筛选与视图">复位</button>
  </div>
  <div class="kgv-types" id="kgv-types" role="group" aria-label="实体类型筛选"></div>
  <div class="kgv-stage">
    <div id="kgv-network"></div>
    <div class="kgv-empty is-hidden" id="kgv-empty">
      <b>还没有记录到实体</b>
      <span>先在故事里行动，世界才会在这里生长。</span>
    </div>
  </div>
  <section class="kgv-timeline is-hidden" id="kgv-timeline" aria-label="回合时间轴">
    <div class="kgv-tl-head">
      <h2 class="kgv-tl-title">回合谱系</h2>
      <div class="kgv-tl-readout">
        <span>回看至 <b id="kgv-turn-label">T0</b></span>
        <span class="kgv-tl-summary" id="kgv-turn-summary"></span>
        <button id="kgv-btn-latest" class="kgv-btn-latest" type="button">回到最新</button>
      </div>
    </div>
    <div class="kgv-turns" id="kgv-turns" role="group" aria-label="选择回合"></div>
    <div class="kgv-tl-range">
      <span id="kgv-turn-min">T0</span>
      <input id="kgv-turn" type="range" min="0" max="0" value="0" step="1" aria-label="选择回看的回合">
      <span id="kgv-turn-max">T0</span>
    </div>
    <div class="kgv-changes" id="kgv-changes" aria-live="polite"></div>
  </section>
  <aside class="kgv-detail is-hidden" id="kgv-detail" aria-label="实体详情"></aside>
</div>
<script>__VIS_RUNTIME__</script>
<script>window.kgPayload = __KG_PAYLOAD_JSON__;</script>
<script>__VIEWER_JS__</script>
</body>
</html>
""".strip()


_VIEWER_JS = r"""
(function () {
  var P = window.kgPayload || { nodes: [], edges: [], meta: {} };
  var META = P.meta || {};
  var TURN_CHANGES = META.turnChanges || {};
  var TYPE_STYLE = P.typeStyles || {};
  var REL_STYLE = P.relationStyles || {};
  var DEFAULT_STYLE = TYPE_STYLE.unknown || { color: '#606A63', label: '未知', shape: 'triangleDown' };
  var VERMILION = '#AD3925';
  var PAPER = '#FAF8F1';
  var PINE = '#103F34';
  var INK = '#172F29';

  var stage = document.getElementById('kgv-network');
  var detailBox = document.getElementById('kgv-detail');
  var emptyBox = document.getElementById('kgv-empty');
  var statsBox = document.getElementById('kgv-stats');
  var typesBox = document.getElementById('kgv-types');
  var timelineBox = document.getElementById('kgv-timeline');
  var turnsBox = document.getElementById('kgv-turns');
  var changesBox = document.getElementById('kgv-changes');
  var turnInput = document.getElementById('kgv-turn');
  var turnLabel = document.getElementById('kgv-turn-label');
  var turnSummary = document.getElementById('kgv-turn-summary');
  var turnMinLabel = document.getElementById('kgv-turn-min');
  var turnMaxLabel = document.getElementById('kgv-turn-max');
  var latestBtn = document.getElementById('kgv-btn-latest');
  var searchInput = document.getElementById('kgv-search');
  var btnLabels = document.getElementById('kgv-btn-labels');
  var btnRel = document.getElementById('kgv-btn-rel');
  var btnPhysics = document.getElementById('kgv-btn-physics');
  var btnFit = document.getElementById('kgv-btn-fit');

  var byId = {};
  P.nodes.forEach(function (node) { byId[node.id] = node; });

  var state = {
    types: {},
    turn: META.turnMax || 0,
    labels: true,
    relLabels: (META.edgeCount || 0) > 0 && (META.edgeCount || 0) <= 10,
    physics: (META.nodeCount || 0) > 0,
    search: '',
    selected: null,
    hovered: null,
    focusSet: null,
    visibleNodes: {},
    visibleEdges: {}
  };
  (META.types || []).forEach(function (type) { state.types[type.type] = true; });

  function esc(value) {
    return String(value === undefined || value === null ? '' : value)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function hexToRgb(hex) {
    var value = String(hex || '').replace('#', '');
    if (value.length !== 6) { return [96, 106, 99]; }
    return [
      parseInt(value.substr(0, 2), 16),
      parseInt(value.substr(2, 2), 16),
      parseInt(value.substr(4, 2), 16)
    ];
  }

  function styleOf(node) {
    return TYPE_STYLE[node.type] || DEFAULT_STYLE;
  }

  function shapeOf(type) {
    var style = TYPE_STYLE[type] || DEFAULT_STYLE;
    return style.shape || 'dot';
  }

  function colorOf(type) {
    var style = TYPE_STYLE[type] || DEFAULT_STYLE;
    return style.color || DEFAULT_STYLE.color;
  }

  function turnRecord(turn) {
    return TURN_CHANGES[String(turn)] || {};
  }

  function listOf(record, key) {
    var value = record[key];
    return Array.isArray(value) ? value : [];
  }

  function changeCounts(record) {
    return {
      entities: listOf(record, 'newEntities').length,
      relations: listOf(record, 'newRelations').length,
      states: listOf(record, 'stateChanges').length,
      confirmed: listOf(record, 'confirmedRelations').length,
      mentioned: listOf(record, 'lastMentioned').length
    };
  }

  function summaryText(record) {
    var counts = changeCounts(record);
    var parts = [];
    if (counts.entities) { parts.push('+' + counts.entities + ' 实体'); }
    if (counts.relations) { parts.push('+' + counts.relations + ' 关系'); }
    if (counts.states) { parts.push(counts.states + ' 状态变化'); }
    if (counts.confirmed) { parts.push(counts.confirmed + ' 再次确认'); }
    if (counts.mentioned) { parts.push(counts.mentioned + ' 最近提及'); }
    return parts.length ? parts.join(' · ') : '本回合无新增记录';
  }

  function turnTitle(turn, record) {
    var counts = changeCounts(record);
    var parts = [];
    if (counts.entities) { parts.push(counts.entities + ' 个新增实体'); }
    if (counts.relations) { parts.push(counts.relations + ' 条新增关系'); }
    if (counts.states) { parts.push(counts.states + ' 项状态变化'); }
    if (counts.confirmed) { parts.push(counts.confirmed + ' 条再次确认关系'); }
    if (counts.mentioned) { parts.push(counts.mentioned + ' 个最近提及实体'); }
    return 'T' + turn + '：' + (parts.length ? parts.join('，') : '没有记录到变化');
  }

  /* ── static chrome ─────────────────────────────────────── */
  statsBox.innerHTML =
    '<span class="kgv-chip"><b>' + (META.nodeCount || 0) + '</b> 实体</span>' +
    '<span class="kgv-chip"><b>' + (META.edgeCount || 0) + '</b> 关系</span>' +
    '<span class="kgv-chip">回合 <b>T' + (META.turnMin || 0) + '–T' + (META.turnMax || 0) + '</b></span>';

  typesBox.innerHTML = (META.types || []).map(function (type) {
    var style = TYPE_STYLE[type.type] || DEFAULT_STYLE;
    var rgb = hexToRgb(style.color);
    return '<button type="button" class="kgv-type" data-type="' + esc(type.type) +
      '" aria-pressed="true" style="--c:' + esc(style.color) +
      ';--c-ink:' + esc(style.color) +
      ';--c-soft:rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.10)' +
      ';--c-line:rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.38)">' +
      '<span class="kgv-shape" data-shape="' + esc(style.shape || 'dot') + '"></span>' +
      esc(type.label) + ' <b>' + type.count + '</b></button>';
  }).join('');

  var hasGraph = (META.nodeCount || 0) > 0 || (META.edgeCount || 0) > 0;
  var turnMin = META.turnMin || 0;
  var turnMax = META.turnMax || 0;
  timelineBox.classList.toggle('is-hidden', !hasGraph);
  turnInput.min = turnMin;
  turnInput.max = turnMax;
  turnInput.value = turnMax;
  turnMinLabel.textContent = 'T' + turnMin;
  turnMaxLabel.textContent = 'T' + turnMax;
  turnLabel.textContent = 'T' + turnMax;
  if (!hasGraph) {
    searchInput.disabled = true;
    btnLabels.disabled = true;
    btnRel.disabled = true;
    btnPhysics.disabled = true;
    btnFit.disabled = true;
  }

  btnRel.classList.toggle('is-on', state.relLabels);
  btnRel.setAttribute('aria-pressed', state.relLabels ? 'true' : 'false');
  btnPhysics.classList.toggle('is-on', state.physics);
  btnPhysics.setAttribute('aria-pressed', state.physics ? 'true' : 'false');

  /* ── network ───────────────────────────────────────────── */
  var nodesDS = new vis.DataSet([]);
  var edgesDS = new vis.DataSet([]);

  var options = {
    autoResize: true,
    layout: { improvedLayout: true },
    physics: {
      enabled: state.physics,
      solver: 'forceAtlas2Based',
      forceAtlas2Based: {
        gravitationalConstant: -90,
        centralGravity: 0.02,
        springLength: 130,
        springConstant: 0.05,
        damping: 0.7,
        avoidOverlap: 0.9
      },
      stabilization: { iterations: 300, updateInterval: 25, fit: true },
      minVelocity: 0.6
    },
    interaction: {
      hover: true,
      tooltipDelay: 120,
      dragNodes: true,
      zoomView: true,
      navigationButtons: false,
      keyboard: false,
      multiselect: false
    },
    nodes: {
      borderWidthSelected: 3,
      shadow: { enabled: true, color: 'rgba(23,47,41,.16)', size: 10, x: 0, y: 3 }
    },
    edges: {
      arrows: { to: { enabled: true, scaleFactor: 0.55 } },
      smooth: { type: 'curvedCW', roundness: 0.12 },
      font: {
        size: 10, color: INK, strokeWidth: 3, strokeColor: PAPER,
        align: 'middle', vadjust: -2,
        face: "'Noto Sans SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"
      },
      selectionWidth: 1.5
    }
  };

  var network = new vis.Network(stage, { nodes: nodesDS, edges: edgesDS }, options);
  window.kgNetwork = network;
  window.kgState = state;
  window.kgDebug = function () {
    var visible = [];
    P.nodes.forEach(function (node) { if (visibleNode(node)) { visible.push(node.id); } });
    return {
      turn: state.turn,
      visible: visible,
      dsIds: nodesDS.getIds(),
      sameDataset: nodesDS === network.body.data.nodes,
      changes: turnRecord(state.turn)
    };
  };

  function toVisNode(node) {
    var style = styleOf(node);
    var isNew = node.createdTurn === state.turn;
    return {
      id: node.id,
      label: state.labels ? node.label : '',
      shape: node.shape,
      size: node.size,
      color: {
        background: style.color,
        border: isNew ? VERMILION : node.borderColor,
        highlight: { background: style.color, border: VERMILION },
        hover: { background: style.color, border: VERMILION }
      },
      borderWidth: isNew ? Math.max(3, node.borderWidth) : node.borderWidth,
      shadow: {
        enabled: node.shadow || isNew,
        color: isNew ? 'rgba(173,57,37,.28)' : 'rgba(23,47,41,.16)',
        size: isNew ? 12 : 10, x: 0, y: 3
      },
      font: {
        color: INK, size: node.fontSize, strokeWidth: 3,
        strokeColor: PAPER, face: "'Noto Sans SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif",
        multi: true, align: 'center'
      },
      title: node.tooltip,
      kg: node
    };
  }

  function toVisEdge(edge) {
    var isNew = edge.createdTurn === state.turn;
    return {
      id: edge.id,
      from: edge.from,
      to: edge.to,
      label: state.relLabels ? edge.relation : '',
      color: {
        color: edge.color,
        opacity: isNew ? 0.95 : 0.78,
        highlight: edge.color,
        hover: edge.color,
        inherit: false
      },
      width: isNew ? edge.width + 0.8 : edge.width,
      dashes: edge.dashes,
      font: {
        size: 10, color: INK, strokeWidth: 3, strokeColor: PAPER,
        align: 'middle', face: "'Noto Sans SC', 'Microsoft YaHei', sans-serif"
      },
      title: edge.tooltip,
      kg: edge
    };
  }

  function matchesSearch(node) {
    if (!state.search) { return true; }
    var haystack = (node.name + ' ' + node.typeLabel + ' ' + (node.description || '') + ' ' + (node.emotion || '')).toLowerCase();
    return haystack.indexOf(state.search) >= 0;
  }

  function visibleNode(node) {
    if (state.types[node.type] === false) { return false; }
    if (state.focusSet && !state.focusSet[node.id]) { return false; }
    return node.createdTurn <= state.turn && matchesSearch(node);
  }

  var fitTimer = null;

  function applyFilter() {
    var positions = {};
    try { positions = network.getPositions(); } catch (err) { positions = {}; }

    var visible = {};
    var visNodes = [];
    P.nodes.forEach(function (node) {
      if (!visibleNode(node)) { return; }
      visible[node.id] = true;
      visNodes.push(toVisNode(node));
    });
    var visEdges = [];
    var visibleEdgeIds = {};
    P.edges.forEach(function (edge) {
      if (!visible[edge.from] || !visible[edge.to] || edge.createdTurn > state.turn) { return; }
      visibleEdgeIds[edge.id] = true;
      visEdges.push(toVisEdge(edge));
    });

    nodesDS.clear();
    nodesDS.add(visNodes);
    edgesDS.clear();
    edgesDS.add(visEdges);
    state.visibleNodes = visible;
    state.visibleEdges = visibleEdgeIds;

    if (!state.physics) {
      var keep = {};
      Object.keys(positions).forEach(function (id) {
        if (visible[id]) { keep[id] = positions[id]; }
      });
      if (Object.keys(keep).length) { network.setPositions(keep); }
    }

    emptyBox.classList.toggle('is-hidden', visNodes.length > 0);
    if (state.selected && !visible[state.selected]) {
      state.selected = null;
      detailBox.classList.add('is-hidden');
    }
    paint();
    fitView(true);
    if (fitTimer) { clearTimeout(fitTimer); }
    fitTimer = setTimeout(function () { fitView(true); }, 700);
  }

  function fitView(animate) {
    if (!nodesDS.getIds().length) { return; }
    network.fit({
      padding: 52,
      animation: animate ? { duration: 300, easingFunction: 'easeInOutQuad' } : false
    });
  }

  function highlightSet() {
    var focus = state.hovered !== null && state.hovered !== undefined ? state.hovered : state.selected;
    if (focus === null || focus === undefined || !byId[focus]) { return null; }
    var set = {};
    set[focus] = true;
    try {
      network.getConnectedNodes(focus).forEach(function (id) { set[id] = true; });
    } catch (err) { /* 节点可能刚被过滤掉 */ }
    return set;
  }

  function paint() {
    var highlight = highlightSet();
    var nodeUpdates = [];
    P.nodes.forEach(function (node) {
      if (!state.visibleNodes[node.id]) { return; }
      var style = styleOf(node);
      var dimmed = highlight && !highlight[node.id];
      var isNew = node.createdTurn === state.turn;
      var background = dimmed ? node.dimColor : style.color;
      var border = dimmed ? node.dimColor : (isNew ? VERMILION : node.borderColor);
      nodeUpdates.push({
        id: node.id,
        color: {
          background: background,
          border: border,
          highlight: { background: background, border: dimmed ? background : VERMILION },
          hover: { background: background, border: dimmed ? background : VERMILION }
        },
        borderWidth: dimmed ? 1 : (isNew ? Math.max(3, node.borderWidth) : node.borderWidth)
      });
    });
    if (nodeUpdates.length) { nodesDS.update(nodeUpdates); }

    var edgeUpdates = [];
    P.edges.forEach(function (edge) {
      if (!state.visibleEdges[edge.id]) { return; }
      var dimmedEdge = highlight && !(highlight[edge.from] && highlight[edge.to]);
      var isNewEdge = edge.createdTurn === state.turn;
      edgeUpdates.push({
        id: edge.id,
        color: {
          color: edge.color,
          opacity: dimmedEdge ? 0.12 : (isNewEdge ? 0.95 : 0.78),
          highlight: edge.color,
          hover: edge.color,
          inherit: false
        },
        width: isNewEdge ? edge.width + 0.8 : edge.width
      });
    });
    if (edgeUpdates.length) { edgesDS.update(edgeUpdates); }
  }

  /* ── turn timeline and grounded changes ────────────────── */
  function renderTurnRail() {
    var html = '';
    for (var turn = turnMin; turn <= turnMax; turn += 1) {
      var record = turnRecord(turn);
      var counts = changeCounts(record);
      var dots = '';
      if (counts.entities) { dots += '<span class="kgv-dot" aria-hidden="true"></span>'; }
      if (counts.relations) { dots += '<span class="kgv-dot is-rel" aria-hidden="true"></span>'; }
      if (counts.states) { dots += '<span class="kgv-dot is-state" aria-hidden="true"></span>'; }
      html += '<button type="button" class="kgv-turn" data-turn="' + turn +
        '" aria-pressed="false" title="' + esc(turnTitle(turn, record)) + '">' +
        '<span>T' + turn + '</span>' +
        (dots ? '<span class="kgv-turn-dots">' + dots + '</span>' : '') +
        '</button>';
    }
    turnsBox.innerHTML = html;
  }

  function syncTurnUI() {
    turnInput.value = state.turn;
    turnLabel.textContent = 'T' + state.turn;
    var record = turnRecord(state.turn);
    var summary = summaryText(record);
    if (state.focusSet) { summary += ' · 仅看邻居'; }
    turnSummary.textContent = summary;
    latestBtn.disabled = state.turn >= turnMax;
    Array.prototype.forEach.call(turnsBox.querySelectorAll('.kgv-turn'), function (button) {
      var active = parseInt(button.getAttribute('data-turn'), 10) === state.turn;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    renderTurnChanges(record);
  }

  function nodeChip(item, extraClass) {
    var clickable = !!byId[item.id];
    var tag = clickable ? 'button' : 'span';
    var attrs = clickable
      ? ' type="button" data-node="' + esc(item.id) + '"'
      : '';
    return '<' + tag + ' class="kgv-change-chip' + (extraClass ? ' ' + extraClass : '') + '"' + attrs + '>' +
      '<span class="kgv-shape" data-shape="' + esc(shapeOf(item.type)) +
      '" style="--c:' + esc(colorOf(item.type)) + '"></span>' +
      '<b>' + esc(item.name) + '</b></' + tag + '>';
  }

  function relationChip(item, extraClass) {
    var clickable = !!byId[item.from];
    var tag = clickable ? 'button' : 'span';
    var attrs = clickable
      ? ' type="button" data-node="' + esc(item.from) + '"'
      : '';
    return '<' + tag + ' class="kgv-change-chip' + (extraClass ? ' ' + extraClass : '') + '"' + attrs + '>' +
      '<b>' + esc(item.fromName) + '</b>' +
      '<span>—[' + esc(item.relationLabel) + ']→</span>' +
      '<b>' + esc(item.toName) + '</b>' +
      '</' + tag + '>';
  }

  function changeGroup(label, chips) {
    if (!chips.length) { return ''; }
    return '<div class="kgv-change-group"><p class="kgv-change-label">' + esc(label) + '</p>' +
      '<div class="kgv-change-list">' + chips.join('') + '</div></div>';
  }

  function renderTurnChanges(record) {
    var newEntities = listOf(record, 'newEntities');
    var newRelations = listOf(record, 'newRelations');
    var stateChanges = listOf(record, 'stateChanges');
    var confirmed = listOf(record, 'confirmedRelations');
    var mentioned = listOf(record, 'lastMentioned');

    var html = '';
    html += changeGroup('本回合新增实体', newEntities.map(function (item) {
      return nodeChip(item, 'is-new');
    }));
    html += changeGroup('本回合新增关系', newRelations.map(function (item) {
      return relationChip(item, 'is-new');
    }));
    html += changeGroup('本回合状态变化', stateChanges.map(function (item) {
      var pairs = Object.keys(item.changes || {}).map(function (key) {
        return esc(key) + '：' + esc(item.changes[key]);
      }).join('；');
      return '<span class="kgv-change-chip"><b>' + esc(item.name) + '</b><span>' + pairs + '</span></span>';
    }));
    html += changeGroup('本回合再次确认的关系', confirmed.map(function (item) {
      return relationChip(item, '');
    }));
    html += changeGroup('本回合最近提及的实体', mentioned.map(function (item) {
      return nodeChip(item, '');
    }));
    if (!html) {
      html = '<p class="kgv-change-empty">T' + state.turn + ' 没有记录到新增实体、关系或状态变化。</p>';
    }
    html += '<p class="kgv-change-foot">以上内容仅来自图谱已记录字段：创建回合、最近确认回合、最近提及回合与状态历史。</p>';
    changesBox.innerHTML = html;
  }

  function setTurn(turn) {
    var next = parseInt(turn, 10);
    if (isNaN(next)) { next = turnMax; }
    state.turn = Math.max(turnMin, Math.min(turnMax, next));
    syncTurnUI();
    applyFilter();
  }

  /* ── detail card ───────────────────────────────────────── */
  function renderDetail(id) {
    var node = byId[id];
    if (!node) { detailBox.classList.add('is-hidden'); return; }
    var style = styleOf(node);
    var rgb = hexToRgb(style.color);
    var soft = 'rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.10)';
    var line = 'rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.38)';

    var html = '<div class="kgd-head"><h3 class="kgd-name">' + esc(node.name) + '</h3>' +
      '<button type="button" class="kgd-close" data-act="close" title="关闭" aria-label="关闭">' +
      '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M2.5 2.5l9 9M11.5 2.5l-9 9" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>' +
      '</button></div>';
    html += '<div class="kgd-badges">' +
      '<span class="kgd-badge" style="color:' + esc(style.color) + ';border-color:' + line + ';background:' + soft + '">' +
      '<span class="kgv-shape" data-shape="' + esc(node.shape) + '" style="--c:' + esc(style.color) + '"></span>' +
      esc(node.typeLabel) + ' · ' + esc(node.type) + '</span>' +
      '<span class="kgd-badge">' + esc(node.tierLabel) + '</span>' +
      '<span class="kgd-badge">' +
      (node.createdTurn === node.lastTurn
        ? 'T' + node.createdTurn
        : 'T' + node.createdTurn + ' → T' + node.lastTurn) +
      '</span></div>';
    html += '<div class="kgd-importance"><span class="kgd-importance-label">重要性</span>' +
      '<div class="kgd-bar"><i style="width:' + Math.round(node.importance * 100) +
      '%;background:' + esc(style.color) + '"></i></div>' +
      '<span class="kgd-importance-value">' + node.importance.toFixed(2) + '</span></div>';
    html += '<div class="kgd-grid">' +
      '<div class="kgd-cell"><span>提及次数</span><b>' + node.mentions + '</b></div>' +
      '<div class="kgd-cell"><span>玩家提及</span><b>' + node.playerMentions + '</b></div>' +
      '<div class="kgd-cell"><span>关系数</span><b>' + node.degree + '</b></div>' +
      '<div class="kgd-cell"><span>出现回合</span><b>T' + node.createdTurn + '</b></div>' +
      '</div>';
    if (node.description) {
      html += '<div class="kgd-section"><h4>描述</h4><div class="kgd-desc">' +
        esc(node.description) + '</div></div>';
    }
    var statusKeys = Object.keys(node.status || {});
    if (statusKeys.length) {
      html += '<div class="kgd-section"><h4>状态</h4><div class="kgd-grid">';
      statusKeys.slice(0, 6).forEach(function (key) {
        html += '<div class="kgd-cell"><span>' + esc(key) + '</span><b>' +
          esc(node.status[key]) + '</b></div>';
      });
      html += '</div>';
      if (statusKeys.length > 6) {
        html += '<p class="kgv-change-empty">另有 ' + (statusKeys.length - 6) + ' 项状态未展开。</p>';
      }
      html += '</div>';
    }
    if (node.emotion) {
      html += '<div class="kgd-section"><h4>情绪</h4><div class="kgd-desc">' +
        esc(node.emotion) + '</div></div>';
    }
    var historyEntries = Array.isArray(node.statusHistory) ? node.statusHistory.slice().reverse() : [];
    if (historyEntries.length) {
      html += '<div class="kgd-section"><h4>状态变化记录</h4><div class="kgd-history">';
      historyEntries.forEach(function (entry) {
        var pairs = Object.keys(entry.changes || {}).map(function (key) {
          return esc(key) + '：' + esc(entry.changes[key]);
        }).join('；');
        html += '<div class="kgd-history-item"><span class="kgd-history-turn">T' +
          entry.turn + '</span>' + pairs + '</div>';
      });
      html += '</div></div>';
    }
    if (node.relations.length) {
      html += '<div class="kgd-section"><h4>关系 (' + node.relations.length + ')</h4>';
      node.relations.forEach(function (rel) {
        var relStyle = REL_STYLE[rel.relation] || REL_STYLE.related_to || { color: '#636B64' };
        var arrow = rel.direction === 'out'
          ? '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 6h7M6.5 3l3 3-3 3" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
          : '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M10 6H3M5.5 3l-3 3 3 3" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
        html += '<button type="button" class="kgd-rel" data-node="' + esc(rel.targetId) + '" title="置信度 ' + rel.confidence.toFixed(2) + '">' +
          '<span class="kgd-rel-rel" style="color:' + esc(relStyle.color) + '">' + esc(rel.relationLabel) + '</span>' +
          '<span class="kgd-rel-arrow">' + arrow + '</span>' +
          '<span class="kgd-rel-name">' + esc(rel.targetName) + '</span>' +
          '<span class="kgd-rel-turn">T' + rel.turn + '</span></button>';
      });
      html += '</div>';
    }
    html += '<div class="kgd-actions">' +
      '<button type="button" data-act="focus">定位</button>' +
      '<button type="button" data-act="neighbors">只看邻居</button></div>';

    detailBox.innerHTML = html;
    detailBox.classList.remove('is-hidden');
    detailBox.scrollTop = 0;
  }

  function selectNode(id, focus) {
    if (!byId[id]) { return; }
    state.selected = id;
    renderDetail(id);
    if (focus) {
      try {
        network.focus(id, {
          scale: 1.25,
          animation: { duration: 350, easingFunction: 'easeInOutQuad' }
        });
      } catch (err) { /* 节点不可见时忽略 */ }
    }
    paint();
  }

  /* ── events ────────────────────────────────────────────── */
  network.on('click', function (params) {
    if (params.nodes && params.nodes.length) {
      selectNode(params.nodes[0], false);
    } else {
      state.selected = null;
      detailBox.classList.add('is-hidden');
      paint();
    }
  });

  network.on('hoverNode', function (params) {
    state.hovered = params.node;
    paint();
  });

  network.on('blurNode', function () {
    state.hovered = null;
    paint();
  });

  network.on('doubleClick', function (params) {
    if (params.nodes && params.nodes.length) {
      selectNode(params.nodes[0], true);
    }
  });

  network.on('stabilizationIterationsDone', function () {
    fitView(true);
  });

  typesBox.addEventListener('click', function (event) {
    var button = event.target.closest('.kgv-type');
    if (!button) { return; }
    var type = button.getAttribute('data-type');
    state.types[type] = !state.types[type];
    button.classList.toggle('is-off', !state.types[type]);
    button.setAttribute('aria-pressed', state.types[type] ? 'true' : 'false');
    applyFilter();
  });

  turnsBox.addEventListener('click', function (event) {
    var button = event.target.closest('.kgv-turn');
    if (!button) { return; }
    setTurn(button.getAttribute('data-turn'));
  });

  changesBox.addEventListener('click', function (event) {
    var link = event.target.closest('[data-node]');
    if (!link) { return; }
    selectNode(link.getAttribute('data-node'), true);
  });

  searchInput.addEventListener('input', function () {
    state.search = searchInput.value.trim().toLowerCase();
    applyFilter();
  });

  turnInput.addEventListener('input', function () {
    setTurn(turnInput.value);
  });

  latestBtn.addEventListener('click', function () {
    setTurn(turnMax);
  });

  btnLabels.addEventListener('click', function () {
    state.labels = !state.labels;
    this.classList.toggle('is-on', state.labels);
    this.setAttribute('aria-pressed', state.labels ? 'true' : 'false');
    var updates = P.nodes.map(function (node) {
      return { id: node.id, label: state.labels ? node.label : '' };
    }).filter(function (node) { return !!state.visibleNodes[node.id]; });
    if (updates.length) { nodesDS.update(updates); }
  });

  btnRel.addEventListener('click', function () {
    state.relLabels = !state.relLabels;
    this.classList.toggle('is-on', state.relLabels);
    this.setAttribute('aria-pressed', state.relLabels ? 'true' : 'false');
    var updates = P.edges.map(function (edge) {
      return { id: edge.id, label: state.relLabels ? edge.relation : '' };
    }).filter(function (edge) { return !!state.visibleEdges[edge.id]; });
    if (updates.length) { edgesDS.update(updates); }
  });

  btnPhysics.addEventListener('click', function () {
    state.physics = !state.physics;
    this.classList.toggle('is-on', state.physics);
    this.setAttribute('aria-pressed', state.physics ? 'true' : 'false');
    network.setOptions({ physics: { enabled: state.physics } });
  });

  btnFit.addEventListener('click', function () {
    resetView();
  });

  function resetView() {
    state.selected = null;
    state.hovered = null;
    state.focusSet = null;
    state.search = '';
    searchInput.value = '';
    state.turn = turnMax;
    (META.types || []).forEach(function (type) { state.types[type.type] = true; });
    Array.prototype.forEach.call(typesBox.querySelectorAll('.kgv-type'), function (button) {
      button.classList.remove('is-off');
      button.setAttribute('aria-pressed', 'true');
    });
    detailBox.classList.add('is-hidden');
    syncTurnUI();
    applyFilter();
    network.fit({ animation: { duration: 400, easingFunction: 'easeInOutQuad' } });
  }

  detailBox.addEventListener('click', function (event) {
    var close = event.target.closest('[data-act="close"]');
    if (close) {
      state.selected = null;
      detailBox.classList.add('is-hidden');
      paint();
      return;
    }
    var focus = event.target.closest('[data-act="focus"]');
    if (focus && state.selected) {
      try {
        network.focus(state.selected, {
          scale: 1.4,
          animation: { duration: 400, easingFunction: 'easeInOutQuad' }
        });
      } catch (err) { /* 忽略 */ }
      return;
    }
    var neighbours = event.target.closest('[data-act="neighbors"]');
    if (neighbours && state.selected) {
      var keep = {};
      keep[state.selected] = true;
      try {
        network.getConnectedNodes(state.selected).forEach(function (id) { keep[id] = true; });
      } catch (err) { /* 节点可能刚被过滤掉 */ }
      state.focusSet = keep;
      syncTurnUI();
      applyFilter();
      return;
    }
    var link = event.target.closest('.kgd-rel[data-node]');
    if (link) {
      selectNode(link.getAttribute('data-node'), true);
    }
  });

  /* first paint */
  renderTurnRail();
  syncTurnUI();
  applyFilter();
  try {
    network.stabilize(250);
  } catch (err) { /* 物理引擎不可用时忽略 */ }
  fitView(false);
})();
""".strip()


__all__ = ["_STATIC_CSS", "_TEMPLATE", "_VIEWER_JS"]
