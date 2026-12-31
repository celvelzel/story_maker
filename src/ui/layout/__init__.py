"""Layout shell and theme loading for StoryWeaver."""

from __future__ import annotations

import streamlit as st

from .theme import load_theme

_MASTHEAD = """
<header class="app-masthead">
  <div class="brand-lockup">
    <svg class="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="16" cy="16" r="15" fill="none" stroke="currentColor" stroke-width="1.4"/>
      <path d="M16 25 C15.7 21 15.7 16 16 10" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      <path d="M16 18 C11.5 18 9.2 15.5 8.7 11.8 C12.5 11.8 15.2 13.8 16 18Z" fill="currentColor"/>
      <path d="M16 15.6 C20.8 15.2 23.3 12.3 24 8.7 C19.7 8.9 17 11.1 16 15.6Z" fill="currentColor"/>
      <circle cx="16" cy="10" r="1.8" fill="var(--vermilion)"/>
    </svg>
    <span class="wordmark">StoryWeaver</span>
  </div>
  <span class="masthead-rule" aria-hidden="true"></span>
  <span class="masthead-edition">A living genealogy of story</span>
</header>
"""


def load_layout() -> None:
    """Load global styles and the compact folio masthead."""
    load_theme()
    st.markdown(_MASTHEAD, unsafe_allow_html=True)


__all__ = ["load_layout", "load_theme"]
