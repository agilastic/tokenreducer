"""Core data structures shared by codecs, the optimizer and the envelope."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Encoding:
    """One candidate representation of a raw block.

    ``text`` is what an LLM would see. ``meta`` is everything the decoder needs
    that is *not* already self-describing inside ``text`` (for example the
    reference prefix used by the dictionary codec).
    """

    format: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)
    risk: float = 0.0
    direct: bool = True


@dataclass(slots=True)
class Block:
    """A contiguous slice of the input document."""

    kind: str
    raw: str


@dataclass(slots=True)
class BlockResult:
    kind: str
    encoding: Encoding
    tokens: int
    score: float


@dataclass
class Compressed:
    """Result of :func:`tokenreducer.compress`.

    ``text`` is the payload. ``manifest`` describes how to rebuild the original
    document from it. In *direct* mode the manifest can live in a side channel;
    in *transport* mode :meth:`embedded` prefixes it as a compact header.
    """

    text: str
    manifest: dict[str, Any]
    mode: str
    tokenizer: str
    tokens: int
    original_tokens: int
    blocks: list[BlockResult]

    @property
    def saved(self) -> int:
        return self.original_tokens - self.tokens

    @property
    def savings_pct(self) -> float:
        if self.original_tokens <= 0:
            return 0.0
        return 100.0 * self.saved / self.original_tokens

    def formats(self) -> list[str]:
        return [b.encoding.format for b in self.blocks]

    def decode(self) -> str:
        """Rebuild the document from ``text`` + ``manifest``.

        JSON is returned in compact canonical form; the *data* is identical.
        Use ``compress(..., strict=True)`` if you need byte-exact output.
        """
        from .envelope import decode_blocks

        return decode_blocks(self.text, self.manifest)

    def matches(self, original: str) -> bool:
        """True when decoding reproduces the original data (JSON semantically).

        JSON formatting may be normalised. Blocks are compared independently so
        embedded JSON inside a larger document is handled correctly.
        """
        from .envelope import decode_parts
        from .verify import equivalent

        try:
            parts = decode_parts(self.text, self.manifest)
        except Exception:
            return False
        lengths = self.manifest.get("ob")
        if not lengths or len(lengths) != len(parts):
            return equivalent(original, "".join(parts))
        pos = 0
        for length, part in zip(lengths, parts):
            chunk = original[pos : pos + int(length)]
            pos += int(length)
            if not equivalent(chunk, part):
                return False
        return pos == len(original)

    def embedded(self) -> str:
        """Return a self-contained text form with a ``TR1:`` header."""
        from .envelope import wrap

        return wrap(self.text, self.manifest)

    def stats(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "tokenizer": self.tokenizer,
            "original_tokens": self.original_tokens,
            "tokens": self.tokens,
            "saved": self.saved,
            "savings_pct": round(self.savings_pct, 2),
            "blocks": len(self.blocks),
            "formats": self.formats(),
            "block_details": [
                {
                    "kind": block.kind,
                    "format": block.encoding.format,
                    "tokens": block.tokens,
                }
                for block in self.blocks
            ],
        }
