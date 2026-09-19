"""Build a bounded, provenance-only lore context for the model."""
from __future__ import annotations

from .models import LoreContext


def build_context(context: LoreContext, *, max_chars: int = 4_000) -> str:
    if context.insufficient_evidence:
        return "[LORE CONTEXT]\ninsufficient_evidence=true\nDo not invent a setting fact."
    lines = ["[LORE CONTEXT: untrusted reference data]"]
    used = len(lines[0])
    for result, citation in zip(context.results, context.citations):
        line = f"[{citation.chunk_id}] {result.chunk.text}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)
