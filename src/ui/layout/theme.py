"""Warm-paper genealogy folio theme for StoryWeaver."""

from __future__ import annotations

import streamlit as st

_TOKENS: dict[str, str] = {
    "bg": "#FAF8F1",
    "text": "#172F29",
    "muted": "#52645A",
    "panel": "#F1ECE0",
    "panel_border": "#D6D0C2",
    "title": "#172F29",
    "primary": "#AD3925",
    "primary_hover": "#872A1B",
    "input_bg": "#FFFDF7",
    "input_border": "#BAB8AB",
    "paper": "#FAF8F1",
    "paper_raised": "#FFFDF7",
    "paper_deep": "#F1ECE0",
    "ink": "#172F29",
    "pine": "#103F34",
    "vermilion": "#AD3925",
    "rule": "#D6D0C2",
    "rule_strong": "#BAB8AB",
}


def _theme_tokens(mode: str) -> dict[str, str]:
    """Return the folio palette.

    The visual direction intentionally stays light; ``mode`` is accepted for
    compatibility with the previous theme API.
    """
    return dict(_TOKENS)


_THEME_CSS = r"""
<style>
    @font-face {
        font-family: "Newsreader";
        font-style: normal;
        font-weight: 400 700;
        font-display: swap;
        src: url("/app/static/fonts/newsreader-latin.woff2") format("woff2");
        unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
    }
    @font-face {
        font-family: "Newsreader";
        font-style: normal;
        font-weight: 400 700;
        font-display: swap;
        src: url("/app/static/fonts/newsreader-latin-ext.woff2") format("woff2");
        unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF;
    }
    @font-face {
        font-family: "Newsreader";
        font-style: italic;
        font-weight: 400 700;
        font-display: swap;
        src: url("/app/static/fonts/newsreader-italic-latin.woff2") format("woff2");
        unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
    }
    @font-face {
        font-family: "Newsreader";
        font-style: italic;
        font-weight: 400 700;
        font-display: swap;
        src: url("/app/static/fonts/newsreader-italic-latin-ext.woff2") format("woff2");
        unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF;
    }
    @font-face {
        font-family: "Manrope";
        font-style: normal;
        font-weight: 400 800;
        font-display: swap;
        src: url("/app/static/fonts/manrope-latin.woff2") format("woff2");
        unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD;
    }
    @font-face {
        font-family: "Manrope";
        font-style: normal;
        font-weight: 400 800;
        font-display: swap;
        src: url("/app/static/fonts/manrope-latin-ext.woff2") format("woff2");
        unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF;
    }

    :root {
        --paper: #FAF8F1;
        --paper-raised: #FFFDF7;
        --paper-deep: #F1ECE0;
        --ink: #172F29;
        --pine: #103F34;
        --pine-soft: #31574D;
        --vermilion: #AD3925;
        --vermilion-deep: #872A1B;
        --muted: #52645A;
        --rule: #D6D0C2;
        --rule-strong: #BAB8AB;
        --wash: #ECF1EC;
        --wash-warm: #F4ECE5;
        --focus: #AD3925;
        --shadow-soft: 0 18px 44px -30px rgba(23, 47, 41, 0.52);
        --serif: "Newsreader", "Iowan Old Style", "Songti SC", "Noto Serif CJK SC", "Source Han Serif SC", Georgia, serif;
        --sans: "Manrope", "Avenir Next", "PingFang SC", "Microsoft YaHei", sans-serif;
    }

    html {
        color-scheme: light;
        scroll-behavior: smooth;
    }
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: var(--sans);
        color: var(--ink);
    }
    body {
        background: var(--paper);
    }
    .stApp {
        background: var(--paper);
        color: var(--ink);
        border-top: 4px solid var(--pine);
    }
    [data-testid="stAppViewContainer"] {
        background: var(--paper);
    }
    [data-testid="stMain"] {
        background: transparent;
    }
    .block-container {
        max-width: 1440px;
        padding: 3.1rem 3.25rem 7.5rem;
    }
    .stApp:has([data-testid="stChatInput"]) .block-container {
        padding-bottom: 1rem;
    }
    header[data-testid="stHeader"] {
        background: transparent;
        height: 2.6rem;
    }
    [data-testid="stDecoration"] {
        display: none;
    }
    footer {
        display: none;
    }

    ::selection {
        background: #D8E6DC;
        color: var(--pine);
    }
    ::-webkit-scrollbar {
        width: 9px;
        height: 9px;
    }
    ::-webkit-scrollbar-track {
        background: var(--paper-deep);
    }
    ::-webkit-scrollbar-thumb {
        background: #9AA69F;
        border: 2px solid var(--paper-deep);
        border-radius: 8px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: var(--pine-soft);
    }
    * {
        scrollbar-color: #9AA69F var(--paper-deep);
    }
    button:focus-visible,
    input:focus-visible,
    textarea:focus-visible,
    summary:focus-visible,
    a:focus-visible,
    [tabindex]:focus-visible {
        outline: 2px solid var(--focus) !important;
        outline-offset: 2px !important;
    }

    h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        font-family: var(--serif);
        color: var(--ink);
        font-weight: 500;
        letter-spacing: -0.025em;
        text-wrap: balance;
    }
    p, li {
        color: var(--ink);
    }
    a {
        color: var(--pine);
        text-decoration-color: rgba(173, 57, 37, 0.55);
        text-decoration-thickness: 1px;
        text-underline-offset: 0.18em;
    }
    a:hover {
        color: var(--vermilion);
        text-decoration-color: currentColor;
    }
    .stMarkdown, .stMarkdown p {
        overflow-wrap: anywhere;
    }
    code {
        background: var(--paper-deep);
        color: var(--pine);
        border: 1px solid var(--rule);
        border-radius: 2px;
        padding: 0.1rem 0.32rem;
        font-family: "IBM Plex Mono", "Cascadia Code", Consolas, monospace;
        font-size: 0.84em;
    }
    pre {
        background: var(--paper-deep) !important;
        border: 1px solid var(--rule) !important;
        border-radius: 4px !important;
    }
    hr {
        border-color: var(--rule) !important;
        margin: 1.4rem 0 !important;
    }
    .neon-divider {
        border: 0 !important;
        border-top: 1px solid var(--rule) !important;
        height: 0 !important;
        margin: 1.25rem 0 !important;
        background: transparent !important;
    }
    .section-title {
        font-family: var(--sans) !important;
        font-size: 0.7rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.14em !important;
        line-height: 1.4 !important;
        text-transform: uppercase;
        color: var(--pine) !important;
        border-bottom: 1px solid var(--rule);
        padding-bottom: 0.45rem;
        margin: 1.35rem 0 0.65rem;
    }
    .muted-note {
        font-family: var(--sans);
        color: var(--muted);
        font-size: 0.82rem;
        line-height: 1.5;
    }

    /* Masthead */
    .app-masthead {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        padding: 0.1rem 0 0.95rem;
        margin: 0 0 1.65rem;
        border-bottom: 1px solid var(--rule-strong);
    }
    .brand-lockup {
        display: inline-flex;
        align-items: center;
        gap: 0.6rem;
        color: var(--pine);
    }
    .brand-mark {
        width: 1.72rem;
        height: 1.72rem;
        flex: 0 0 auto;
    }
    .wordmark {
        font-family: var(--serif);
        font-size: 1.66rem;
        line-height: 1;
        font-weight: 500;
        letter-spacing: -0.03em;
        color: var(--pine);
    }
    .masthead-rule {
        width: 3.25rem;
        height: 1px;
        background: var(--vermilion);
        flex: 0 0 auto;
    }
    .masthead-edition {
        margin-left: auto;
        font-family: var(--sans);
        font-size: 0.65rem;
        font-weight: 700;
        line-height: 1.4;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: var(--muted);
        text-align: right;
    }

    /* Opening folio */
    .opening-copy {
        padding-top: clamp(0.2rem, 1.6vw, 1.35rem);
    }
    .opening-copy h1 {
        margin: 0 0 1.45rem;
        max-width: 12ch;
        font-family: var(--serif);
        font-size: clamp(3.25rem, 5.7vw, 5.65rem);
        font-weight: 450;
        line-height: 0.92;
        letter-spacing: -0.038em;
        color: var(--ink);
        text-wrap: balance;
    }
    .opening-copy h1 em {
        display: inline-block;
        color: var(--vermilion);
        font-weight: 400;
    }
    .opening-lede {
        max-width: 55ch;
        margin: 0 0 1.8rem;
        font-family: var(--serif);
        font-size: clamp(1.08rem, 1.35vw, 1.28rem);
        line-height: 1.6;
        color: #354940;
    }
    .st-key-start_controls {
        max-width: 39rem;
        padding-top: 1.15rem;
        border-top: 1px solid var(--rule);
    }
    .st-key-start_controls [data-testid="stHorizontalBlock"] {
        align-items: center;
        gap: 0.7rem;
    }
    .st-key-start_controls [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        padding: 0 !important;
    }
    .st-key-start_controls .stButton > button {
        min-height: 2.85rem;
        text-align: center;
    }
    .st-key-start_controls [data-testid="stTextInput"] [data-baseweb="input"] {
        height: 2.85rem;
    }
    .st-key-start_controls .stCaptionContainer,
    .st-key-start_controls [data-testid="stCaptionContainer"] {
        margin-top: 0.15rem;
    }
    .st-key-opening_art_column {
        display: flex;
        justify-content: flex-end;
    }
    .opening-artwork {
        width: 100%;
        max-width: 35rem;
        margin: 0;
        padding-left: 0.4rem;
        text-align: center;
        align-self: flex-start;
    }
    .opening-artwork svg {
        display: block;
        width: auto;
        max-width: 100%;
        max-height: min(68vh, 37rem);
        height: auto;
        margin: 0 auto;
    }
    .opening-artwork figcaption {
        margin: -0.45rem 0 0;
        font-family: var(--sans);
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        line-height: 1.5;
        text-transform: uppercase;
        color: var(--muted);
    }
    .opening-artwork .bgl-node text {
        font-family: var(--sans);
        font-size: 9.5px;
        font-weight: 700;
        letter-spacing: 0.05em;
        fill: var(--pine);
    }
    .opening-artwork .bgl-node--accent text {
        fill: var(--paper-raised);
    }
    .opening-artwork .lineage-thread {
        stroke-dasharray: 1;
        stroke-dashoffset: 1;
        animation: folio-thread-draw 1.15s cubic-bezier(0.16, 1, 0.3, 1) 0.2s forwards;
    }
    @keyframes folio-thread-draw {
        to { stroke-dashoffset: 0; }
    }
    [data-testid="stMarkdownContainer"] > ol.opening-steps {
        width: 100%;
        list-style: none;
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        margin: 2.4rem 0 0;
        padding: 0;
        border-top: 1px solid var(--rule-strong);
        border-bottom: 1px solid var(--rule);
    }
    .opening-steps li {
        display: grid;
        grid-template-columns: auto minmax(0, 1fr);
        gap: 0.72rem;
        align-items: start;
        padding: 1.05rem 1.35rem 1.1rem 0;
    }
    .opening-steps li + li {
        padding-left: 1.35rem;
        border-left: 1px solid var(--rule);
    }
    .step-index {
        padding-top: 0.2rem;
        font-family: var(--sans);
        font-size: 0.64rem;
        font-weight: 700;
        line-height: 1;
        letter-spacing: 0.12em;
        color: var(--vermilion);
        font-variant-numeric: tabular-nums;
    }
    .step-copy strong {
        display: block;
        margin-bottom: 0.22rem;
        font-family: var(--serif);
        font-size: 1.19rem;
        font-weight: 500;
        line-height: 1.18;
        letter-spacing: -0.015em;
        color: var(--ink);
    }
    .step-copy span {
        display: block;
        font-family: var(--sans);
        font-size: 0.78rem;
        line-height: 1.5;
        color: var(--muted);
    }

    /* In-play folio */
    .game-folio-head {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1rem 2rem;
        flex-wrap: wrap;
        margin: 0 0 1.35rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid var(--rule-strong);
    }
    .game-folio-head h1 {
        margin: 0;
        font-family: var(--serif);
        font-size: clamp(2.25rem, 3.4vw, 3.25rem);
        font-weight: 450;
        line-height: 0.98;
        letter-spacing: -0.032em;
        color: var(--ink);
    }
    .folio-meta {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.55rem 0.9rem;
        padding-bottom: 0.2rem;
        font-family: var(--sans);
        font-size: 0.73rem;
        font-weight: 600;
        line-height: 1.5;
        letter-spacing: 0.025em;
        color: var(--muted);
        font-variant-numeric: tabular-nums;
    }
    .folio-meta code {
        max-width: min(28rem, 50vw);
        padding: 0.14rem 0.38rem;
        overflow-wrap: anywhere;
        font-family: var(--sans);
        font-size: 0.7rem;
        color: var(--pine);
    }
    div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) {
        align-items: stretch;
        gap: 0 !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"] {
        min-width: 0;
    }
    div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"]:first-child {
        flex: 0 0 55% !important;
        width: 55% !important;
        padding-right: 2.15rem;
    }
    div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"]:last-child {
        flex: 0 0 45% !important;
        width: 45% !important;
        padding-left: 2.15rem;
        border-left: 1px solid var(--rule);
    }
    .st-key-story_pane,
    .st-key-world_pane {
        min-width: 0;
    }
    div[data-testid="stColumn"]:has(.st-key-world_pane) {
        align-self: flex-start;
        position: sticky;
        top: 1rem;
    }
    .st-key-world_pane iframe[data-testid="stIFrame"] {
        height: clamp(480px, calc(100vh - 11rem), 780px) !important;
    }
    /* Story history */
    .folio-pane-heading {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        margin: 0 0 0.65rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid var(--rule);
    }
    .folio-pane-heading h2 {
        margin: 0;
        font-family: var(--serif);
        font-size: clamp(1.75rem, 2.2vw, 2.15rem);
        font-weight: 500;
        line-height: 1;
        letter-spacing: -0.02em;
        color: var(--ink);
    }
    .folio-pane-heading span {
        font-family: var(--sans);
        font-size: 0.65rem;
        font-weight: 700;
        line-height: 1.4;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--muted);
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stChatMessage"],
    .stChatMessage {
        background: transparent !important;
        border: 0 !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        padding: 0 0 1.35rem !important;
        gap: 0.62rem !important;
    }
    [data-testid="stChatMessage"] > div:first-child {
        flex: 0 0 auto;
    }
    [data-testid="stChatMessage"] img {
        width: 1.85rem !important;
        height: 1.85rem !important;
    }
    [data-testid="stChatMessageContent"] {
        min-width: 0;
        width: 100%;
    }
    [data-testid="stChatMessage"] .stMarkdown {
        width: 100%;
    }
    [data-testid="stChatMessage"] .stMarkdown p {
        margin: 0 0 0.72rem;
    }
    [data-testid="stChatMessage"] .stMarkdown p:last-child {
        margin-bottom: 0;
    }
    [data-testid="stChatMessage"]:has(.entry-label--opening) .stMarkdown p,
    [data-testid="stChatMessage"]:has(.entry-label--story) .stMarkdown p {
        max-width: 68ch;
        font-family: var(--serif);
        font-size: 1.21rem;
        line-height: 1.68;
        color: var(--ink);
    }
    [data-testid="stChatMessage"]:has(.entry-label--dropcap) .stMarkdown p:first-of-type::first-letter {
        float: left;
        padding: 0.08em 0.12em 0 0;
        font-family: var(--serif);
        font-size: 3.55em;
        line-height: 0.78;
        color: var(--vermilion);
    }
    [data-testid="stChatMessage"]:has(.entry-label--player) .stMarkdown p {
        max-width: 68ch;
        font-family: var(--sans);
        font-size: 0.97rem;
        line-height: 1.62;
        color: #2D4038;
    }
    [data-testid="stChatMessage"]:has(.entry-label--story) .stMarkdown li,
    [data-testid="stChatMessage"]:has(.entry-label--opening) .stMarkdown li {
        font-family: var(--serif);
        font-size: 1.12rem;
        line-height: 1.56;
    }
    .entry-label {
        margin-bottom: 0.42rem;
        padding-top: 0.62rem;
        border-top: 1px solid var(--rule);
        font-family: var(--sans);
        font-size: 0.64rem;
        font-weight: 700;
        line-height: 1.3;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--muted);
        font-variant-numeric: tabular-nums;
    }
    .entry-label--opening {
        margin-bottom: 0.25rem;
        padding-top: 0;
        border-top: 0;
        color: var(--vermilion);
    }
    .entry-label--player {
        color: var(--vermilion);
    }
    .entry-label--story {
        color: var(--pine);
    }
    .folded-label {
        margin: 0.4rem 0 0.35rem;
        font-family: var(--sans);
        font-size: 0.62rem;
        font-weight: 700;
        line-height: 1.3;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--vermilion);
    }
    .empty-note {
        margin: 0;
        font-family: var(--serif);
        font-size: 1.1rem;
        line-height: 1.5;
        color: var(--muted);
    }

    /* Branch choices */
    .branch-heading {
        margin: 1.25rem 0 0.8rem;
        padding-top: 1rem;
        border-top: 1px solid var(--rule-strong);
    }
    .branch-heading h3 {
        margin: 0 0 0.22rem;
        font-family: var(--serif);
        font-size: 1.72rem;
        font-weight: 500;
        line-height: 1.1;
        letter-spacing: -0.02em;
        color: var(--ink);
    }
    .branch-heading p {
        margin: 0;
        font-family: var(--sans);
        font-size: 0.82rem;
        line-height: 1.55;
        color: var(--muted);
    }
    div[class*="st-key-branch_option_"] {
        margin-top: 0.6rem;
    }
    .option-meta {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.3rem 0.8rem;
        margin-bottom: 0.3rem;
        font-family: var(--sans);
        font-size: 0.62rem;
        font-weight: 600;
        line-height: 1.4;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: var(--muted);
    }
    .option-meta b {
        color: var(--pine);
        font-weight: 700;
    }
    div[class*="st-key-branch_option_"] .stButton > button {
        min-height: 3rem;
        padding: 0.78rem 0.95rem;
        background: rgba(255, 253, 247, 0.64);
        border: 1px solid var(--rule-strong);
        border-radius: 4px;
        color: var(--ink);
        text-align: left;
        line-height: 1.42;
    }
    div[class*="st-key-branch_option_"] .stButton > button > div {
        justify-content: flex-start;
        width: 100%;
    }
    div[class*="st-key-branch_option_"] .stButton > button span {
        width: 100%;
        text-align: left;
    }
    div[class*="st-key-branch_option_"] .stButton > button:hover {
        background: var(--wash);
        border-color: var(--pine);
        color: var(--pine);
        transform: translateX(2px);
    }

    /* Evaluation ledger */
    .st-key-evaluation_panel {
        margin-top: 2.7rem;
        padding-top: 1.45rem;
        border-top: 1px solid var(--rule-strong);
    }
    div[data-testid="stHorizontalBlock"]:has(.evaluation-intro):not(:has(.st-key-story_pane)) {
        align-items: end !important;
        gap: 1.5rem;
    }
    .evaluation-intro h2 {
        margin: 0 0 0.3rem;
        font-family: var(--serif);
        font-size: clamp(1.85rem, 2.3vw, 2.28rem);
        font-weight: 500;
        line-height: 1.05;
        letter-spacing: -0.022em;
        color: var(--ink);
    }
    .evaluation-intro p {
        max-width: 66ch;
        margin: 0;
        font-family: var(--sans);
        font-size: 0.82rem;
        line-height: 1.55;
        color: var(--muted);
    }
    .metric-group-title {
        margin: 1.2rem 0 0.15rem;
        font-family: var(--sans);
        font-size: 0.66rem;
        font-weight: 700;
        line-height: 1.4;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--pine);
    }
    [data-testid="stMetric"] {
        min-height: 4.55rem;
        padding: 0.62rem 0.1rem 0.38rem !important;
        background: transparent !important;
        border: 0 !important;
        border-top: 1px solid var(--rule) !important;
        border-radius: 0 !important;
        box-shadow: none !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        font-family: var(--sans) !important;
        font-size: 0.64rem !important;
        font-weight: 700 !important;
        line-height: 1.35 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase;
        color: var(--muted) !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        font-family: var(--serif) !important;
        font-size: 1.68rem !important;
        font-weight: 500 !important;
        line-height: 1.12 !important;
        color: var(--ink) !important;
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] * {
        font-family: var(--sans) !important;
        font-size: 0.69rem !important;
        font-weight: 600 !important;
        font-variant-numeric: tabular-nums;
    }

    /* Common controls */
    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {
        min-height: 2.75rem;
        padding: 0.62rem 0.95rem;
        border: 1px solid var(--rule-strong);
        border-radius: 4px;
        background: rgba(255, 253, 247, 0.72);
        color: var(--ink);
        box-shadow: none;
        font-family: var(--sans);
        font-size: 0.84rem;
        font-weight: 650;
        line-height: 1.35;
        letter-spacing: 0.01em;
        white-space: normal;
        transition:
            background-color 160ms cubic-bezier(0.16, 1, 0.3, 1),
            border-color 160ms cubic-bezier(0.16, 1, 0.3, 1),
            color 160ms cubic-bezier(0.16, 1, 0.3, 1),
            transform 160ms cubic-bezier(0.16, 1, 0.3, 1),
            box-shadow 160ms cubic-bezier(0.16, 1, 0.3, 1);
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: var(--wash);
        border-color: var(--pine);
        color: var(--pine);
    }
    .stButton > button *,
    .stDownloadButton > button *,
    .stFormSubmitButton > button * {
        color: inherit !important;
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"],
    [data-testid="stBaseButton-primary"] {
        background: var(--vermilion) !important;
        border-color: var(--vermilion) !important;
        color: #FFFDF7 !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background: var(--vermilion-deep) !important;
        border-color: var(--vermilion-deep) !important;
        color: #FFFDF7 !important;
        transform: translateY(-1px);
        box-shadow: 0 9px 18px -14px rgba(135, 42, 27, 0.72);
    }
    .stButton > button:disabled,
    .stDownloadButton > button:disabled,
    .stFormSubmitButton > button:disabled,
    [data-testid="stBaseButton-primary"]:disabled {
        background: #ECE7DB !important;
        border-color: var(--rule) !important;
        color: #647169 !important;
        box-shadow: none !important;
        transform: none !important;
        cursor: not-allowed;
        opacity: 1 !important;
    }
    .stDownloadButton > button {
        width: 100%;
    }

    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stTextArea"] [data-baseweb="textarea"] {
        background: var(--paper-raised) !important;
        border: 1px solid var(--rule-strong) !important;
        border-radius: 3px !important;
        box-shadow: none !important;
    }
    [data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
    [data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
    [data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {
        border-color: var(--pine) !important;
        box-shadow: 0 0 0 1px var(--pine) !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea {
        background: transparent !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        caret-color: var(--vermilion) !important;
        font-family: var(--sans) !important;
        font-size: 0.92rem !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stNumberInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: #65726B !important;
        opacity: 1 !important;
    }
    [data-testid="stTextInput"] label,
    [data-testid="stNumberInput"] label,
    [data-testid="stTextArea"] label,
    [data-testid="stSelectbox"] label,
    [data-testid="stSlider"] label,
    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label,
    [data-testid="stToggle"] label {
        font-family: var(--sans) !important;
        color: var(--ink) !important;
        font-size: 0.8rem !important;
        font-weight: 600;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: var(--paper-raised) !important;
        border-color: var(--rule-strong) !important;
        border-radius: 3px !important;
        color: var(--ink) !important;
        font-family: var(--sans);
    }
    [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="popover"] [data-baseweb="menu"] {
        background: var(--paper-raised) !important;
        border: 1px solid var(--rule-strong) !important;
        border-radius: 4px !important;
        box-shadow: var(--shadow-soft) !important;
    }
    [data-baseweb="popover"] [role="option"] {
        background: transparent !important;
        color: var(--ink) !important;
        font-family: var(--sans);
    }
    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] [aria-selected="true"] {
        background: var(--wash) !important;
        color: var(--pine) !important;
    }

    [data-testid="stExpander"] {
        margin: 0.55rem 0 !important;
        border: 0 !important;
        border-top: 1px solid var(--rule) !important;
        border-bottom: 1px solid var(--rule) !important;
        border-radius: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    [data-testid="stExpander"] details {
        border: 0 !important;
        border-radius: 0 !important;
        background: transparent !important;
    }
    [data-testid="stExpander"] summary {
        padding: 0.76rem 0.08rem !important;
        background: transparent !important;
        color: var(--ink) !important;
        font-family: var(--sans) !important;
        font-size: 0.84rem !important;
        font-weight: 650 !important;
        line-height: 1.45 !important;
    }
    [data-testid="stExpander"] summary:hover,
    [data-testid="stExpander"] summary:hover p {
        color: var(--vermilion) !important;
    }
    [data-testid="stExpander"] summary svg {
        color: var(--pine) !important;
    }
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        padding: 0.12rem 0.08rem 0.85rem !important;
    }

    [data-testid="stToggle"] [data-baseweb="checkbox"] > div:first-child {
        background: #C9C9C0 !important;
    }
    [data-testid="stToggle"] [data-baseweb="checkbox"]:has(input:checked) > div:first-child {
        background: var(--pine) !important;
    }
    [data-testid="stToggle"] [data-baseweb="checkbox"] [role="checkbox"] {
        background: transparent !important;
    }
    [data-testid="stToggle"] svg {
        color: var(--paper-raised) !important;
    }
    [data-testid="stSlider"] [role="slider"] {
        background: var(--vermilion) !important;
        border-color: var(--paper-raised) !important;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background: var(--pine) !important;
    }
    [data-testid="stProgressBar"] > div > div > div {
        background: var(--pine) !important;
    }
    [data-testid="stProgressBar"] > div > div {
        background: #E6E0D4 !important;
    }
    .stSelectbox [data-baseweb="select"] [role="button"] {
        color: var(--ink) !important;
    }

    [data-testid="stAlert"],
    div[data-baseweb="notification"] {
        border: 1px solid var(--rule-strong) !important;
        border-radius: 4px !important;
        background: var(--wash) !important;
        color: var(--ink) !important;
        box-shadow: none !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div,
    div[data-baseweb="notification"] p {
        font-family: var(--sans);
        color: var(--ink) !important;
    }
    [data-testid="stAlert"]:has([data-testid="stNotificationContentError"]) {
        background: var(--wash-warm) !important;
        border-color: #C99387 !important;
    }
    [data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]) {
        background: #F6F0DF !important;
        border-color: #C7B373 !important;
    }
    [data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]) {
        background: var(--wash) !important;
        border-color: #91AA99 !important;
    }
    [data-testid="stSpinner"] svg,
    [data-testid="stSpinner"] i,
    .stSpinner > div {
        color: var(--vermilion) !important;
        border-top-color: var(--vermilion) !important;
    }
    [data-testid="stCaptionContainer"],
    .stCaption {
        color: var(--muted) !important;
        font-family: var(--sans);
        font-size: 0.78rem;
        line-height: 1.5;
    }
    [data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
        font-size: 0.78rem;
    }
    [data-testid="stMarkdownContainer"] > div > p {
        line-height: 1.62;
    }

    /* Inline action field follows all suggested branches. */
    [data-testid="stChatInput"] {
        background: var(--paper-raised) !important;
        border: 1px solid var(--rule-strong) !important;
        border-radius: 5px !important;
        box-shadow: 0 10px 28px -24px rgba(23, 47, 41, 0.62) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--pine) !important;
        box-shadow: 0 0 0 1px var(--pine) !important;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] [contenteditable="true"],
    [data-testid="stChatInput"] input {
        background: transparent !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        caret-color: var(--vermilion) !important;
        font-family: var(--sans) !important;
        font-size: 0.95rem !important;
        line-height: 1.5 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInput"] [contenteditable="true"]::before,
    [data-testid="stChatInput"] input::placeholder {
        color: #66736C !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInputSubmitButton"] {
        color: var(--pine) !important;
        background: transparent !important;
        border-radius: 3px !important;
    }
    [data-testid="stChatInputSubmitButton"]:hover {
        color: var(--paper-raised) !important;
        background: var(--pine) !important;
    }
    [data-testid="stChatInputSubmitButton"]:disabled {
        color: #9CA59F !important;
        background: transparent !important;
    }

    /* Sidebar base; panel-specific styling lives with the sidebar section. */
    section[data-testid="stSidebar"],
    .stSidebar {
        background: var(--paper-deep) !important;
        border-right: 1px solid var(--rule) !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding: 1.5rem 1.25rem 4rem;
    }
    [data-testid="stSidebarCollapsedControl"] button {
        background: var(--paper-raised) !important;
        border: 1px solid var(--rule) !important;
        color: var(--pine) !important;
        box-shadow: none !important;
    }
    [role="dialog"],
    dialog,
    .stModal {
        background: var(--paper-raised) !important;
        color: var(--ink) !important;
        border: 1px solid var(--rule-strong) !important;
        border-radius: 6px !important;
        box-shadow: var(--shadow-soft) !important;
    }
    [role="dialog"] h1,
    [role="dialog"] h2,
    [role="dialog"] h3,
    .stModal h1,
    .stModal h2,
    .stModal h3 {
        color: var(--ink) !important;
        font-family: var(--serif) !important;
    }

    div[class*="st-key-branch_option_"] button,
    div[class*="st-key-branch_option_"] button * {
        justify-content: flex-start !important;
        text-align: left !important;
    }
    [data-testid="stCaptionContainer"] *,
    [data-testid="stCaptionContainer"] {
        opacity: 1 !important;
        color: var(--muted) !important;
    }
    @media (max-width: 1100px) {
        .block-container {
            padding: 2.9rem 2rem 7rem;
        }
        div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"]:first-child {
            padding-right: 1.5rem;
        }
        div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"]:last-child {
            padding-left: 1.5rem;
        }
    }
    @media (max-width: 900px) {
        .block-container {
            padding: 2.65rem 1.35rem 7rem;
        }
        .app-masthead {
            flex-wrap: wrap;
            gap: 0.55rem 0.8rem;
        }
        .masthead-edition {
            flex-basis: 100%;
            margin-left: 0;
            text-align: left;
        }
        div[data-testid="stHorizontalBlock"]:has(.st-key-opening_copy) {
            flex-direction: column !important;
            gap: 1.5rem !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.st-key-opening_copy) > div[data-testid="stColumn"] {
            flex: 0 0 100% !important;
            width: 100% !important;
        }
        .opening-artwork {
            max-width: 26rem;
            margin: 0 auto;
            padding-left: 0;
        }
        .opening-artwork svg {
            max-height: 26rem;
        }
        [data-testid="stMarkdownContainer"] > ol.opening-steps {
            grid-template-columns: 1fr;
        }
        .opening-steps li + li {
            padding-left: 0;
            border-left: 0;
            border-top: 1px solid var(--rule);
        }
        div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) {
            flex-direction: column !important;
            gap: 1.8rem !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"]:first-child,
        div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"]:last-child {
            flex: 0 0 auto !important;
            width: 100% !important;
            padding-left: 0;
            padding-right: 0;
        }
        div[data-testid="stHorizontalBlock"]:has(.st-key-story_pane) > div[data-testid="stColumn"]:last-child {
            padding-top: 1.6rem;
            border-left: 0;
            border-top: 1px solid var(--rule-strong);
        }
        div[data-testid="stColumn"]:has(.st-key-world_pane) {
            position: static;
        }
        .st-key-world_pane iframe[data-testid="stIFrame"] {
            height: 840px !important;
        }
    }
    @media (max-width: 640px) {
        .block-container {
            padding: 2.35rem 0.95rem 6.8rem;
        }
        .masthead-rule {
            display: none;
        }
        .wordmark {
            font-size: 1.48rem;
        }
        .opening-copy h1 {
            font-size: clamp(2.8rem, 14vw, 4.1rem);
        }
        .st-key-start_controls [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            align-items: stretch !important;
        }
        .st-key-start_controls [data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 0 0 auto !important;
            width: 100% !important;
        }
        .opening-artwork svg {
            max-height: 22rem;
        }
        .game-folio-head {
            align-items: flex-start;
        }
        .folio-meta code {
            max-width: 70vw;
        }
        [data-testid="stChatMessage"]:has(.entry-label--opening) .stMarkdown p,
        [data-testid="stChatMessage"]:has(.entry-label--story) .stMarkdown p {
            font-size: 1.13rem;
            line-height: 1.63;
        }
        div[data-testid="stHorizontalBlock"]:has(.evaluation-intro):not(:has(.st-key-story_pane)) {
            flex-direction: column !important;
            align-items: stretch !important;
        }
        div[data-testid="stHorizontalBlock"]:has(.evaluation-intro):not(:has(.st-key-story_pane)) > div[data-testid="stColumn"] {
            flex: 0 0 auto !important;
            width: 100% !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            font-size: 1.45rem !important;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            transition-duration: 0.001ms !important;
            animation-duration: 0.001ms !important;
            animation-iteration-count: 1 !important;
        }
        .opening-artwork .lineage-thread {
            stroke-dashoffset: 0;
        }
    }
</style>
"""


def load_theme() -> None:
    """Inject the global folio styles into the Streamlit page."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


__all__ = ["load_theme"]
