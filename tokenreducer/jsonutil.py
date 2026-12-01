"""Shared JSON, JSONL and Markdown-table helpers.

The splitter, the codecs and the verifier all need to agree on what counts as
"the same data". Keeping the parsing and comparison logic here avoids subtle
differences between selection and verification.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

_DECODER = json.JSONDecoder()
_MD_SEP = re.compile(r"^:?-{3,}:?$")


def parse_json_stream(text: str) -> list[Any] | None:
    """Parse whitespace-separated JSON values (JSONL, pretty JSONL, ...).

    Returns ``None`` as soon as any non-whitespace text is not a JSON value.
    """

    values: list[Any] = []
    index = 0
    size = len(text)
    while index < size:
        while index < size and text[index].isspace():
            index += 1
        if index >= size:
            break
        try:
            value, end = _DECODER.raw_decode(text, index)
        except Exception:
            return None
        values.append(value)
        index = end
    return values


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def json_equal(left: Any, right: Any) -> bool:
    """Semantic JSON equality.

    Key order, integer/float spelling and ``NaN`` are normalised. Booleans are
    never equal to numbers, even though ``True == 1`` in Python.
    """

    if isinstance(left, bool) or isinstance(right, bool):
        return (
            isinstance(left, bool)
            and isinstance(right, bool)
            and left == right
        )
    if _is_number(left) and _is_number(right):
        if isinstance(left, float) and isinstance(right, float):
            if math.isnan(left) and math.isnan(right):
                return True
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if type(left) is not type(right):
        return False
    return left == right


def _split_md_row(line: str) -> list[str]:
    cells: list[str] = []
    buf: list[str] = []
    index = 0
    while index < len(line):
        char = line[index]
        if char == "\\" and index + 1 < len(line):
            buf.append(char)
            buf.append(line[index + 1])
            index += 2
        elif char == "|":
            cells.append("".join(buf).strip())
            buf = []
            index += 1
        else:
            buf.append(char)
            index += 1
    cells.append("".join(buf).strip())
    return cells


def parse_md_table(text: str) -> list[list[str]] | None:
    """Return ``[header, separator, *data_rows]`` for a Markdown table.

    Outer pipes are optional. Returns ``None`` for anything that is not a table
    with at least one data row.
    """

    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 3:
        return None

    rows: list[list[str]] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        rows.append(_split_md_row(stripped))

    width = len(rows[0])
    if width == 0 or len(rows[1]) != width:
        return None
    if not all(_MD_SEP.match(cell) for cell in rows[1]):
        return None
    if any(len(row) != width for row in rows):
        return None
    return rows


def md_table_equal(left: list[list[str]], right: list[list[str]]) -> bool:
    """Compare header and data cells, ignoring padding and separator details."""

    return left[0] == right[0] and left[2:] == right[2:]
