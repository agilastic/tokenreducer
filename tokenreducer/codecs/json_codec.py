"""JSON codecs: compact JSON, JSON Lines and repeated-key elimination."""

from __future__ import annotations

import json
from typing import Any

from ..fenced import parse_fence
from ..jsonutil import parse_json_stream, parse_md_table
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
        .replace("~", "\\~")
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
            out.append(
                {"n": "\n", "r": "\r", "\\": "\\", "|": "|", "~": "~"}.get(nxt, nxt)
            )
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


def _table_keys(rows: list[dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    return keys


def _type_code(values: list[Any]) -> str:
    if not values:
        return "z"
    if all(isinstance(value, str) for value in values):
        return "s"
    if all(isinstance(value, bool) for value in values):
        return "b"
    if all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    ):
        return "n"
    if all(value is None for value in values):
        return "z"
    return "x"


def _encode_typed(rows: list[dict[str, Any]]) -> str | None:
    keys = _table_keys(rows)
    if not keys:
        return None

    types = []
    for key in keys:
        values = [row[key] for row in rows if key in row]
        types.append(_type_code(values))

    lines = ["|".join(f"{_escape(key)}:{typ}" for key, typ in zip(keys, types))]
    for row in rows:
        cells: list[str] = []
        for key, typ in zip(keys, types):
            if key not in row:
                cells.append("~")
            elif typ == "s":
                cells.append(_escape(row[key]))
            elif typ == "z":
                cells.append("")
            else:
                cells.append(_escape(_dump(row[key])))
        lines.append("|".join(cells))
    return "\n".join(lines)


def _decode_typed(text: str) -> list[dict[str, Any]]:
    lines = text.split("\n")
    header: list[tuple[str, str]] = []
    for cell in _split_row(lines[0]):
        key, sep, typ = cell.rpartition(":")
        if not sep or typ not in "sbnzx":
            raise ValueError("typed table has an invalid header cell")
        header.append((_unescape(key), typ))

    rows: list[dict[str, Any]] = []
    for line in lines[1:]:
        cells = _split_row(line)
        if len(cells) != len(header):
            raise ValueError("typed table row has the wrong number of cells")
        row: dict[str, Any] = {}
        for (key, typ), cell in zip(header, cells):
            if cell == "~":
                continue
            if typ == "s":
                row[key] = _unescape(cell)
            elif typ == "z":
                row[key] = None
            else:
                row[key] = _load(_unescape(cell))
        rows.append(row)
    return rows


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


class JsonlCompactCodec(Codec):
    """Compact every value in a JSON Lines stream, one value per line."""

    name = "jsonl_compact"
    risk = 0.04

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        values = parse_json_stream(raw)
        if values is None or len(values) < 2:
            return None
        newline = raw.endswith("\n")
        text = "\n".join(_dump(value) for value in values)
        return Encoding(self.name, text + ("\n" if newline else ""), {"nl": newline}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        values = parse_json_stream(text)
        if values is None:
            raise ValueError("not a JSON Lines stream")
        body = "\n".join(_dump(value) for value in values)
        return body + ("\n" if meta.get("nl") else "")


class TableCodec(Codec):
    """Repeated-key elimination for arrays of objects.

    ``[{"id":1,"name":"A"}, {"id":2,"name":"B"}]`` becomes::

        id|name
        1|"A"
        2|"B"

    Keys are written once. Cell values are compact JSON so strings, numbers,
    booleans, nulls and nested structures all round-trip without type tags.
    Rows may omit keys: an empty cell means "key absent", while a present value
    always has at least one character (``null``, ``0``, ``""``, ...).
    """

    name = "table"
    risk = 0.10
    hint = "Header row; cells are JSON."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            data = _load(raw)
        except Exception:
            return None
        if not isinstance(data, list) or len(data) < 2:
            return None
        if not all(isinstance(row, dict) for row in data):
            return None
        keys = _table_keys(data)
        if not keys:
            return None

        lines = ["|".join(_escape(str(key)) for key in keys)]
        for row in data:
            lines.append(
                "|".join(
                    _escape(_dump(row[key])) if key in row else "" for key in keys
                )
            )
        return Encoding(self.name, "\n".join(lines), {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        lines = text.split("\n")
        keys = [_unescape(cell) for cell in _split_row(lines[0])]
        rows = []
        for line in lines[1:]:
            cells = [_unescape(cell) for cell in _split_row(line)]
            if len(cells) != len(keys):
                raise ValueError("table row has the wrong number of cells")
            row = {}
            for key, cell in zip(keys, cells):
                if cell == "":
                    continue
                row[key] = _load(cell)
            rows.append(row)
        return _dump(rows)


class TableTypedCodec(Codec):
    """Like :class:`TableCodec`, but drops JSON quotes for typed columns.

    The header records a per-column type (``s`` string, ``n`` number, ``b``
    boolean, ``z`` null, ``x`` mixed/JSON), so most cells are plain text.
    ``~`` marks a key that is absent from that row.
    """

    name = "table_typed"
    risk = 0.16
    hint = "key:type; s=string n=number b=bool z=null x=JSON; ~=absent."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            data = _load(raw)
        except Exception:
            return None
        if not isinstance(data, list) or len(data) < 2:
            return None
        if not all(isinstance(row, dict) for row in data):
            return None
        text = _encode_typed(data)
        if text is None:
            return None
        return Encoding(self.name, text, {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        return _dump(_decode_typed(text))


class JsonlTableCodec(Codec):
    """JSON Lines -> repeated-key table.

    Input is a stream of JSON objects, whether compact or pretty-printed.
    Decoding restores compact JSONL, so the original line-oriented shape is
    preserved (not converted to a JSON array).
    """

    name = "jsonl_table"
    risk = 0.12
    hint = "Header row; one record per line."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        rows = parse_json_stream(raw)
        if rows is None or len(rows) < 2:
            return None
        if not all(isinstance(row, dict) for row in rows):
            return None
        table = TableCodec()
        encoded = table.encode(_dump(rows), ctx)
        if encoded is None:
            return None
        return Encoding(
            self.name, encoded.text, {"nl": raw.endswith("\n")}, self.risk
        )

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        rows = _load(TableCodec().decode(text, {}))
        body = "\n".join(_dump(row) for row in rows)
        return body + ("\n" if meta.get("nl") else "")


class JsonlTypedTableCodec(Codec):
    """JSON Lines -> typed table (see :class:`TableTypedCodec`)."""

    name = "jsonl_typed_table"
    risk = 0.18
    hint = "key:type; s,n,b,z,x; ~=absent; one record per line."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        rows = parse_json_stream(raw)
        if rows is None or len(rows) < 2:
            return None
        if not all(isinstance(row, dict) for row in rows):
            return None
        text = _encode_typed(rows)
        if text is None:
            return None
        return Encoding(self.name, text, {"nl": raw.endswith("\n")}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        rows = _decode_typed(text)
        body = "\n".join(_dump(row) for row in rows)
        return body + ("\n" if meta.get("nl") else "")


class MarkdownTableCodec(Codec):
    """Remove padding and repeated separator width from a Markdown table."""

    name = "md_table"
    risk = 0.10
    hint = "Markdown table; the first row is the header."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        rows = parse_md_table(raw)
        if rows is None:
            return None
        header, separator, data = rows[0], rows[1], rows[2:]
        compact_separator = []
        for cell in separator:
            left = cell.startswith(":")
            right = cell.endswith(":")
            compact_separator.append(
                (":" if left else "") + "---" + (":" if right else "")
            )
        lines = ["|".join(header), "|".join(compact_separator)]
        lines.extend("|".join(row) for row in data)
        text = "\n".join(lines) + ("\n" if raw.endswith("\n") else "")
        return Encoding(self.name, text, {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        return text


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
