"""Helpers for fenced Markdown code blocks."""

from __future__ import annotations

import re

FENCE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)\n"
    r"(?P<body>.*?)\n(?P=indent)(?P=fence)[ \t]*$",
    re.DOTALL,
)


def is_fence(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("```") or stripped.startswith("~~~")


def parse_fence(text: str) -> re.Match[str] | None:
    return FENCE_RE.match(text)
