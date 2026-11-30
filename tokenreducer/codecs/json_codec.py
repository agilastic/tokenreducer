"""JSON codecs: compact JSON, JSON Lines and repeated-key elimination."""

from __future__ import annotations

import json
from typing import Any

from ..fenced import parse_fence
from ..model import Encoding
from .base import Codec


def _load(raw: str) -> Any:
    return json.loads(raw)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=True)


def _escape(cell: str) -> str:
    return (
        cell.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _unescape(cell: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(cell):
        ch = cell[i]
        if ch == "\\" and i + 1 < len(cell):
            nxt = cell[i + 1]
            out.append({"n": "\n", "r": "\r", "\\": "\\", "|": "|"}.get(nxt, nxt))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_row(line: str) -> list[str]:
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            buf.append(ch)
            buf.append(line[i + 1])
            i += 2
        elif ch == "|":
            cells.append("".join(buf))
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1
    cells.append("".join(buf))
    return cells


class CompactJsonCodec(Codec):
    """Remove all insignificant whitespace from a JSON document."""

    name = "compact_json"
    risk = 0.02

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            data = _load(raw)
        except Exception:
            return None
        return Encoding(self.name, _dump(data), {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        _load(text)  # validate
        return text


class JsonLinesCodec(Codec):
    """A JSON array becomes one value per line (great for logs and RAG hits)."""

    name = "jsonl"
    risk = 0.04

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            data = _load(raw)
        except Exception:
            return None
        if not isinstance(data, list) or len(data) < 2:
            return None
        return Encoding(self.name, "\n".join(_dump(item) for item in data), {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        items = [_load(line) for line in text.split("\n") if line.strip()]
        return _dump(items)


class TableCodec(Codec):
    """Repeated-key elimination for homogeneous arrays of objects.

    ``[{"id":1,"name":"A"}, {"id":2,"name":"B"}]`` becomes::

        id|name
        1|"A"
        2|"B"

    Keys are written once. Cell values are compact JSON so strings, numbers,
    booleans, nulls and nested structures all round-trip without type tags.
    """

    name = "table"
    risk = 0.10

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            data = _load(raw)
        except Exception:
            return None
        if not isinstance(data, list) or len(data) < 2:
            return None
        if not all(isinstance(row, dict) for row in data):
            return None
        keys = list(data[0].keys())
        if not keys:
            return None
        for row in data:
            if list(row.keys()) != keys:
                return None

        lines = ["|".join(_escape(str(k)) for k in keys)]
        for row in data:
            lines.append("|".join(_escape(_dump(row[k])) for k in keys))
        return Encoding(self.name, "\n".join(lines), {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        lines = text.split("\n")
        keys = [_unescape(cell) for cell in _split_row(lines[0])]
        rows = []
        for line in lines[1:]:
            cells = [_unescape(cell) for cell in _split_row(line)]
            if len(cells) != len(keys):
                raise ValueError("table row has the wrong number of cells")
            rows.append({k: _load(cell) for k, cell in zip(keys, cells)})
        return _dump(rows)


class JsonlTableCodec(Codec):
    """JSON Lines -> repeated-key table.

    Input is one compact JSON object per line. Decoding restores JSONL, so the
    original line-oriented shape is preserved (not converted to a JSON array).
    """

    name = "jsonl_table"
    risk = 0.12

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        trailing_newline = raw.endswith("\n")
        lines = [line for line in raw.split("\n") if line.strip()]
        if len(lines) < 2:
            return None
        if "\n".join(lines) + ("\n" if trailing_newline else "") != raw:
            return None  # internal blank lines / CRLF: keep it simple
        try:
            rows = [_load(line) for line in lines]
        except Exception:
            return None
        if not all(isinstance(row, dict) for row in rows):
            return None
        table = TableCodec()
        encoded = table.encode(_dump(rows), ctx)
        if encoded is None:
            return None
        return Encoding(
            self.name, encoded.text, {"nl": trailing_newline}, self.risk
        )

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        rows = _load(TableCodec().decode(text, {}))
        body = "\n".join(_dump(row) for row in rows)
        return body + ("\n" if meta.get("nl") else "")


class FencedJsonCodec(Codec):
    """Compact JSON inside a Markdown code fence, preserving the fence.

    Only fences whose info string is empty or mentions ``json`` are considered.
    The fence indentation, marker and info string are preserved.
    """

    name = "fenced_json"
    risk = 0.04

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        match = parse_fence(raw)
        if match is None:
            return None
        info = match.group("info").strip()
        if info and "json" not in info.lower():
            return None
        try:
            data = _load(match.group("body"))
        except Exception:
            return None
        text = (
            f"{match.group('indent')}{match.group('fence')}{match.group('info')}\n"
            f"{_dump(data)}\n"
            f"{match.group('indent')}{match.group('fence')}"
        )
        return Encoding(self.name, text, {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        match = parse_fence(text)
        if match is None:
            raise ValueError("not a fenced code block")
        data = _load(match.group("body"))
        return (
            f"{match.group('indent')}{match.group('fence')}{match.group('info')}\n"
            f"{_dump(data)}\n"
            f"{match.group('indent')}{match.group('fence')}"
        )
