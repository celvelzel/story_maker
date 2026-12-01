"""Let a console print everything a report writes.

Windows consoles often use a code page that cannot encode every
character a report uses.  Without this, one symbol that the code page
cannot hold ends the run with an encoding error in the middle of a
report.  The character is replaced instead; the report still finishes.
"""
from __future__ import annotations

import sys

__all__ = ["use_safe_console"]


def use_safe_console() -> None:
    """Let the standard streams replace what their encoding cannot hold."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")

