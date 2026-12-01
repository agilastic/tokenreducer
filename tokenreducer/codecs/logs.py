"""Prefix extraction for logs and other line-oriented data.

Runs of consecutive lines sharing a long prefix are emitted once::

    §P0=2026-11-30T12:00:00Z INFO service=
    request id=1 ok
    request id=2 ok
    §P0.

The prefix marker is chosen to be absent from the payload, so the end marker
cannot collide with a real line.
"""

from __future__ import annotations

import re
from typing import Any

from ..model import Encoding
from ._refs import choose_prefix
from .base import Codec

_MIN_PREFIX = 16
_MIN_RUN = 3


def _lcp(a: str, b: str) -> str:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return a[:i]


class LogPrefixCodec(Codec):
    name = "log_prefix"
    risk = 0.08
    hint = "@P0=... prefix; @P0. ends it."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        if "\n" not in raw:
            return None
        prefix = choose_prefix(raw)
        if prefix is None:
            return None

        lines = raw.split("\n")
        out: list[str] = []
        groups = 0
        i = 0
        while i < len(lines):
            j = i
            shared = lines[i]
            while j + 1 < len(lines) and lines[j + 1].strip():
                shared = _lcp(shared, lines[j + 1])
                if len(shared) < _MIN_PREFIX:
                    break
                j += 1
            if j - i + 1 >= _MIN_RUN and len(shared) >= _MIN_PREFIX:
                tag = f"{prefix}P{groups}"
                out.append(f"{tag}={shared}")
                out.extend(line[len(shared) :] for line in lines[i : j + 1])
                out.append(f"{tag}.")
                groups += 1
                i = j + 1
            else:
                out.append(lines[i])
                i += 1

        if not groups:
            return None

        text = "\n".join(out)
        if ctx.tokens(text) >= ctx.tokens(raw) - ctx.min_savings:
            return None
        return Encoding(self.name, text, {"p": prefix}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        prefix = meta.get("p", "§")
        marker = re.compile(rf"^{re.escape(prefix)}P(\d+)=(.*)$")
        lines = text.split("\n")
        out: list[str] = []
        i = 0
        while i < len(lines):
            match = marker.match(lines[i])
            if not match:
                out.append(lines[i])
                i += 1
                continue
            tag = f"{prefix}P{match.group(1)}"
            shared = match.group(2)
            i += 1
            while i < len(lines) and lines[i] != tag + ".":
                out.append(shared + lines[i])
                i += 1
            if i < len(lines):
                i += 1  # skip end marker
        return "\n".join(out)
