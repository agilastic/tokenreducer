"""Binary transport codecs (Mode B).

These are not LLM-readable. They exist for storage/transport, and are only
considered by the optimizer in ``transport`` mode (where the objective is
bytes, not tokens).
"""

from __future__ import annotations

import base64
import gzip
import lzma
from typing import Any

from ..model import Encoding
from .base import Codec


class _BinaryCodec(Codec):
    algo = ""
    risk = 1.0
    direct = False

    def _compress(self, data: bytes) -> bytes:  # pragma: no cover - abstract
        raise NotImplementedError

    def _decompress(self, data: bytes) -> bytes:  # pragma: no cover - abstract
        raise NotImplementedError

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        try:
            packed = self._compress(raw.encode("utf-8"))
        except Exception:
            return None
        text = base64.b64encode(packed).decode("ascii")
        return Encoding(self.name, text, {"a": self.algo}, self.risk, False)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        return self._decompress(base64.b64decode(text)).decode("utf-8")


class GzipCodec(_BinaryCodec):
    name = "gzip"
    algo = "gzip"

    def _compress(self, data: bytes) -> bytes:
        return gzip.compress(data, compresslevel=9, mtime=0)

    def _decompress(self, data: bytes) -> bytes:
        return gzip.decompress(data)


class LzmaCodec(_BinaryCodec):
    name = "lzma"
    algo = "lzma"

    def _compress(self, data: bytes) -> bytes:
        return lzma.compress(data, preset=9)

    def _decompress(self, data: bytes) -> bytes:
        return lzma.decompress(data)


class ZstdCodec(_BinaryCodec):
    name = "zstd"
    algo = "zstd"

    def available(self) -> bool:
        try:
            import zstandard  # noqa: F401
        except Exception:
            return False
        return True

    def _compress(self, data: bytes) -> bytes:
        import zstandard

        return zstandard.ZstdCompressor(level=19).compress(data)

    def _decompress(self, data: bytes) -> bytes:
        import zstandard

        return zstandard.ZstdDecompressor().decompress(data)


class BrotliCodec(_BinaryCodec):
    name = "brotli"
    algo = "brotli"

    def available(self) -> bool:
        try:
            import brotli  # noqa: F401
        except Exception:
            return False
        return True

    def _compress(self, data: bytes) -> bytes:
        import brotli

        return brotli.compress(data, quality=11)

    def _decompress(self, data: bytes) -> bytes:
        import brotli

        return brotli.decompress(data)
