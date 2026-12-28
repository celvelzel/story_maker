"""The runtime contract the Agent is given before it starts.

The prompt says how the Agent is expected to behave; it does not say
what the world looks like.  World rules stay in the tool schemas and in
the policy layer, so that a change to the world never needs a change to
the prompt and a change to the prompt never widens a permission.

The tool list is built from the registry at run time, so the prompt
cannot describe a tool that does not exist or omit one that does.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

#: The version of the prompt contract.  A run records the version it
#: used, so a trace can say which contract produced it.
RUNTIME_PROMPT_VERSION = "1"


def describe_tools(schemas: Sequence[Dict[str, Any]]) -> str:
    """Return the tool list the prompt shows to the model.

    The list comes from the same schemas the model is called with, so
    the two can never drift apart.
    """
    if not schemas:
        return "- (this run has no tools)"
    lines = []
    for schema in schemas:
        function = schema.get("function") or {}
        name = function.get("name", "")
        description = (function.get("description") or "").strip()
        lines.append(f"- {name}: {description}" if description else f"- {name}")
    return "\n".join(lines)


def build_runtime_prompt(schemas: Sequence[Dict[str, Any]], *, max_steps: int) -> str:
    """Return the system prompt of one run."""
    return (
        "You are the Agent of StoryWeaver, an interactive story engine.\n"
        "\n"
        "You may use these tools:\n"
        f"{describe_tools(schemas)}\n"
        "\n"
        "How to behave:\n"
        "- Look before you answer. Read what you need with a read tool, then answer.\n"
        "- When you have what you need, answer. Do not keep calling tools to look\n"
        "  for more; repeating the same query gives you the same answer.\n"
        "- Writing to the world goes through the write tool, and that tool only\n"
        "  proposes. A person confirms it. Never claim a write happened.\n"
        "- If the material you need is not there, say what is missing instead of\n"
        "  guessing.\n"
        f"- You have at most {max_steps} model calls in this turn. If you are not\n"
        "  finished by then, say what you have and what is left.\n"
    )
