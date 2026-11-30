"""JSON -> TOML codec.

TOML is only a win for some shapes (nested configuration, scalar-heavy tables).
The optimizer measures it like any other candidate, and the codec refuses any
document it cannot represent losslessly (``null`` values, non-object roots,
mixed arrays of tables, ...).
"""

from __future__ import annotations

import json
import re
import tomllib
from typing import Any

from ..model import Encoding
from .base import Codec

_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(key: str) -> str:
    return key if _BARE_KEY.match(key) else json.dumps(key, ensure_ascii=False)


def _path(parts: list[str]) -> str:
    return ".".join(_key(part) for part in parts)


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        # JSON string escapes are a subset of TOML basic-string escapes.
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return "nan"
        if value == float("inf"):
            return "inf"
        if value == float("-inf"):
            return "-inf"
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_value(item) for item in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(f"{_key(k)} = {_value(v)}" for k, v in value.items())
        return "{" + inner + "}"
    raise TypeError(f"TOML cannot represent {type(value).__name__}")


def _emit_table(obj: dict[str, Any], path: list[str], out: list[str]) -> None:
    scalars: list[tuple[str, Any]] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    arrays: list[tuple[str, list[dict[str, Any]]]] = []

    for key, value in obj.items():
        if isinstance(value, dict):
            tables.append((key, value))
        elif (
            isinstance(value, list)
            and value
            and all(isinstance(item, dict) for item in value)
        ):
            arrays.append((key, value))
        else:
            scalars.append((key, value))

    for key, value in scalars:
        out.append(f"{_key(key)} = {_value(value)}")

    for key, table in tables:
        child = path + [key]
        out.append("")
        out.append(f"[{_path(child)}]")
        _emit_table(table, child, out)

    for key, items in arrays:
        child = path + [key]
        for item in items:
            out.append("")
            out.append(f"[[{_path(child)}]]")
            _emit_table(item, child, out)


def to_toml(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    out: list[str] = []
    try:
        _emit_table(data, [], out)
    except TypeError:
        return None
    text = "\n".join(out).strip()
    return text + "\n" if text else ""


def from_toml(text: str) -> str:
    data = tomllib.loads(text)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=True)


class TomlCodec(Codec):
    name = "toml"
    risk = 0.06

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            data = json.loads(raw)
        except Exception:
            return None
        text = to_toml(data)
        if text is None:
            return None
        return Encoding(self.name, text, {}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        return from_toml(text)
