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
    hint_tokens: int = 0
    header_tokens: int = 0
    embedded_tokens: int = 0

    @property
    def saved(self) -> int:
        return self.original_tokens - self.tokens

    @property
    def savings_pct(self) -> float:
        """Payload-only reduction (no decoder hint, no TR1 header)."""

        if self.original_tokens <= 0:
            return 0.0
        return 100.0 * self.saved / self.original_tokens

    @property
    def total_tokens(self) -> int:
        """Payload plus the once-per-document decoder hint."""

        return self.tokens + self.hint_tokens

    @property
    def net_saved(self) -> int:
        return self.original_tokens - self.total_tokens

    @property
    def net_savings_pct(self) -> float:
        """Reduction after paying for the decoder hint."""

        if self.original_tokens <= 0:
            return 0.0
        return 100.0 * self.net_saved / self.original_tokens

    @property
    def embedded_savings_pct(self) -> float:
        """Reduction when the TR1 header is part of the payload."""

        if self.original_tokens <= 0:
            return 0.0
        return (
            100.0 * (self.original_tokens - self.embedded_tokens) / self.original_tokens
        )

    def formats(self) -> list[str]:
        return [b.encoding.format for b in self.blocks]

    def hints(self) -> list[str]:
        """Distinct decoder instructions needed to read the payload.

        These are the strings whose token count is reported as
        ``hint_tokens``. Send them alongside the payload in direct mode (or use
        a system prompt that says the same thing); they are not embedded in
        ``text``.
        """

        from .codecs import get_codec

        hints: list[str] = []
        for block in self.blocks:
            hint = getattr(get_codec(block.encoding.format), "hint", "")
            if hint and hint not in hints:
                hints.append(hint)
        return hints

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
            "hint_tokens": self.hint_tokens,
            "hints": self.hints(),
            "total_tokens": self.total_tokens,
            "net_saved": self.net_saved,
            "net_savings_pct": round(self.net_savings_pct, 2),
            "header_tokens": self.header_tokens,
            "embedded_tokens": self.embedded_tokens,
            "embedded_savings_pct": round(self.embedded_savings_pct, 2),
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
