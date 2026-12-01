"""Lossless verification helpers.

A candidate is only eligible if decoding it reproduces the original data.
For JSON payloads we accept semantic equality (key order and whitespace are
normalised); for plain text we require byte-exact equality. Set ``strict=True``
to require byte-exact equality everywhere.
"""

from __future__ import annotations

import json
from typing import Any

from .fenced import parse_fence
from .jsonutil import (
    json_equal,
    md_table_equal,
    parse_json_stream,
    parse_md_table,
)
from .model import Encoding


def equivalent(original: str, decoded: str) -> bool:
    if original == decoded:
        return True

    try:
        if json_equal(json.loads(original), json.loads(decoded)):
            return True
    except Exception:
        pass

    left_values = parse_json_stream(original)
    right_values = parse_json_stream(decoded)
    if (
        left_values is not None
        and right_values is not None
        and len(left_values) >= 2
        and len(left_values) == len(right_values)
        and json_equal(left_values, right_values)
    ):
        return True

    left_table = parse_md_table(original)
    right_table = parse_md_table(decoded)
    if left_table is not None and right_table is not None:
        return md_table_equal(left_table, right_table)

    left = parse_fence(original)
    right = parse_fence(decoded)
    if left is not None and right is not None:
        identity = ("indent", "fence", "info")
        if any(left.group(k) != right.group(k) for k in identity):
            return False
        try:
            return json_equal(
                json.loads(left.group("body")), json.loads(right.group("body"))
            )
        except Exception:
            return False
    return False


def verify(
    raw: str,
    encoding: Encoding,
    codec: Any,
    strict: bool = False,
) -> bool:
    try:
        decoded = codec.decode(encoding.text, encoding.meta)
    except Exception:
        return False
    if strict:
        return decoded == raw
    return equivalent(raw, decoded)
