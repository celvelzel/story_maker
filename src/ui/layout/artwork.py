"""Authored vector artwork for the StoryWeaver interface."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_ASSET_DIR = Path(__file__).with_name("assets")


@lru_cache(maxsize=4)
def _read_asset(name: str) -> str:
    return (_ASSET_DIR / name).read_text(encoding="utf-8")


def opening_artwork_html() -> str:
    """Return the original botanical genealogy plate with its folio caption."""
    illustration = _read_asset("botanical_genealogy.svg")
    return (
        '<figure class="opening-artwork">'
        f"{illustration}"
        "<figcaption>Three turns, one living lineage</figcaption>"
        "</figure>"
    )


def avatar_path(role: str) -> str:
    """Return the local vector mark used for a chat role."""
    filename = "player_seal.svg" if role == "user" else "assistant_leaf.svg"
    return str(_ASSET_DIR / filename)


__all__ = ["opening_artwork_html", "avatar_path"]
