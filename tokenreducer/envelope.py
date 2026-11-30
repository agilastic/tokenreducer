"""Self-describing transport envelope.

The manifest is a small JSON object::

    {"v":1,"m":"hybrid","t":"cl100k_base",
     "b":[["compact_json",{},412],["dict",{"p":"@"},88]],
     "ot":1234,"ct":456}

``b`` lists ``[format, meta, char_length]`` per block; the body is simply the
concatenation of the encoded blocks, so decoding slices by length.
"""

from __future__ import annotations

import base64
import gzip
import json
import lzma
import zlib
from typing import Any

HEADER = "TR1:"
BINARY_MAGIC = b"TRB1:"


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def encode_manifest(manifest: dict[str, Any]) -> str:
    payload = json.dumps(
        manifest, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return _b64e(zlib.compress(payload, 9))


def decode_manifest(header: str) -> dict[str, Any]:
    return json.loads(zlib.decompress(_b64d(header)).decode("utf-8"))


def wrap(text: str, manifest: dict[str, Any]) -> str:
    return HEADER + encode_manifest(manifest) + "\n" + text


def unwrap(payload: str) -> tuple[str, dict[str, Any]]:
    first, sep, body = payload.partition("\n")
    if not sep or not first.startswith(HEADER):
        raise ValueError("payload does not start with a TR1: header")
    return body, decode_manifest(first[len(HEADER) :])


def decode_parts(body: str, manifest: dict[str, Any]) -> list[str]:
    from .codecs import get_codec

    pos = 0
    parts: list[str] = []
    for entry in manifest.get("b", []):
        fmt, meta, length = entry
        length = int(length)
        chunk = body[pos : pos + length]
        if len(chunk) != length:
            raise ValueError(
                f"truncated payload: block {fmt} needs {length} chars, "
                f"got {len(chunk)}"
            )
        pos += length
        parts.append(get_codec(fmt).decode(chunk, meta or {}))
    if pos != len(body) and body[pos:].strip():
        raise ValueError(
            f"manifest/body length mismatch: consumed {pos} of {len(body)} chars"
        )
    return parts


def decode_blocks(body: str, manifest: dict[str, Any]) -> str:
    return "".join(decode_parts(body, manifest))


def pack(text: str, manifest: dict[str, Any], algo: str = "gzip") -> bytes:
    """Pack an embedded payload into a binary container."""

    raw = wrap(text, manifest).encode("utf-8")
    if algo == "gzip":
        compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    elif algo == "lzma":
        compressed = lzma.compress(raw, preset=9)
    elif algo == "zstd":
        import zstandard

        compressed = zstandard.ZstdCompressor(level=19).compress(raw)
    elif algo == "brotli":
        import brotli

        compressed = brotli.compress(raw, quality=11)
    else:
        raise ValueError(f"unknown pack algorithm {algo!r}")
    return BINARY_MAGIC + algo.encode("ascii") + b"\n" + compressed


def unpack(data: bytes) -> tuple[str, dict[str, Any]]:
    if not data.startswith(BINARY_MAGIC):
        raise ValueError("not a TRB1 binary container")
    head, _, compressed = data.partition(b"\n")
    algo = head[len(BINARY_MAGIC) :].decode("ascii")
    if algo == "gzip":
        raw = gzip.decompress(compressed)
    elif algo == "lzma":
        raw = lzma.decompress(compressed)
    elif algo == "zstd":
        import zstandard

        raw = zstandard.ZstdDecompressor().decompress(compressed)
    elif algo == "brotli":
        import brotli

        raw = brotli.decompress(compressed)
    else:
        raise ValueError(f"unknown pack algorithm {algo!r}")
    return unwrap(raw.decode("utf-8"))
