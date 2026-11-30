"""Split a document into contiguous, independently optimised blocks.

The concatenation of all blocks is exactly the input text, which is what makes
per-block compression reversible without inline markers. Block kinds drive
which codecs are worth trying:

===========  =====================================================
kind         candidates
===========  =====================================================
json         compact JSON, JSONL, table, TOML, YAML, dictionary
table        dictionary (already tabular)
log          prefix extraction, dictionary
code         dictionary
text/blank   dictionary, abbreviation
===========  =====================================================
"""

from __future__ import annotations

import json
import re

from .fenced import is_fence
from .model import Block

_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_LOG_LINE = re.compile(
    r"^\s*(?:"
    r"\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
    r"|\d{2}:\d{2}:\d{2}"
    r"|\[(?:INFO|WARN|WARNING|ERROR|DEBUG|TRACE|FATAL)\]"
    r"|(?:INFO|WARN|WARNING|ERROR|DEBUG|TRACE|FATAL)\b"
    r")"
)


def _is_table_row(line: str) -> bool:
    return bool(_TABLE_ROW.match(line))


def _is_table_sep(line: str) -> bool:
    return "-" in line and bool(_TABLE_SEP.match(line))


def _is_log_line(line: str) -> bool:
    return bool(_LOG_LINE.match(line))


def _is_json(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{":
        return False
    try:
        json.loads(stripped)
    except Exception:
        return False
    return True


def _is_jsonl(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    parsed = []
    for line in lines:
        try:
            parsed.append(json.loads(line))
        except Exception:
            return False
    return any(isinstance(item, dict) for item in parsed)


def _json_span(lines: list[str], start: int) -> int | None:
    """Return the exclusive end line of a JSON value starting at ``start``."""

    first = lines[start].lstrip()
    if not first or first[0] not in "[{":
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, min(len(lines), start + 5000)):
        for ch in lines[index]:
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
        if depth == 0:
            candidate = "".join(lines[start : index + 1])
            try:
                json.loads(candidate)
            except Exception:
                return None
            return index + 1
    return None


def split_document(text: str) -> list[Block]:
    if not text:
        return []
    if _is_json(text):
        return [Block("json", text)]
    if _is_jsonl(text):
        return [Block("jsonl", text)]

    lines = text.splitlines(keepends=True)
    blocks: list[Block] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        bare = line.rstrip("\r\n")

        if is_fence(bare):
            j = i + 1
            while j < n and not is_fence(lines[j]):
                j += 1
            if j < n:
                j += 1
            blocks.append(Block("code", "".join(lines[i:j])))
            i = j
            continue

        span = _json_span(lines, i)
        if span is not None and len("".join(lines[i:span]).strip()) >= 24:
            blocks.append(Block("json", "".join(lines[i:span])))
            i = span
            continue

        if _is_table_row(bare) and i + 1 < n and _is_table_sep(
            lines[i + 1].rstrip("\r\n")
        ):
            j = i
            while j < n and _is_table_row(lines[j].rstrip("\r\n")):
                j += 1
            blocks.append(Block("table", "".join(lines[i:j])))
            i = j
            continue

        if _is_log_line(bare):
            j = i + 1
            while j < n:
                nxt = lines[j].rstrip("\r\n")
                if _is_log_line(nxt) or (nxt[:1] in (" ", "\t") and nxt.strip()):
                    j += 1
                else:
                    break
            if j - i >= 3:
                blocks.append(Block("log", "".join(lines[i:j])))
                i = j
                continue

        if not bare.strip():
            j = i
            while j < n and not lines[j].strip():
                j += 1
            blocks.append(Block("blank", "".join(lines[i:j])))
            i = j
            continue

        j = i + 1
        while j < n:
            nxt = lines[j].rstrip("\r\n")
            if (
                not nxt.strip()
                or is_fence(nxt)
                or _is_table_row(nxt)
                or _is_log_line(nxt)
            ):
                break
            j += 1
        blocks.append(Block("text", "".join(lines[i:j])))
        i = j

    return blocks
