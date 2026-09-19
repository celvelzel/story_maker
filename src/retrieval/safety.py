"""Conservative prompt-injection flags for untrusted lore."""
from __future__ import annotations

import re
from typing import List


PATTERNS = {
    "ignore_instructions": re.compile(r"ignore\s+(?:all|any|the|previous)\s+instructions", re.I),
    "role_spoofing": re.compile(r"(?:system|developer)\s*(?:message|prompt)\s*:", re.I),
    "tool_request": re.compile(r"(?:call|invoke|execute)\s+(?:the\s+)?(?:tool|function)", re.I),
    "secret_request": re.compile(r"(?:api[_ -]?key|password|secret|authorization)\b", re.I),
    "citation_spoofing": re.compile(r"(?:fake|forge|invent)\s+(?:a\s+)?citation", re.I),
}


def detect_injection(text: str) -> List[str]:
    return [name for name, pattern in PATTERNS.items() if pattern.search(text)]


def allow_in_context(text: str) -> tuple[bool, List[str]]:
    flags = detect_injection(text)
    return not bool(flags), flags
