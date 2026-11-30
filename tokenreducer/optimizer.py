"""Candidate-based, tokenizer-aware optimizer.

For every block the optimizer tries a set of codecs, rejects anything that does
not round-trip, scores the survivors with

    C = T_payload + T_hint + lambda * risk * T_payload

and keeps the cheapest. ``lambda`` is the interpretation-risk penalty: 0 means
"only tokens matter", higher values make exotic formats less attractive.
"""

from __future__ import annotations

from typing import Any

from .adaptive import split_document
from .codecs import all_codecs, get_codec
from .context import Context
from .envelope import decode_blocks, unwrap
from .model import Block, BlockResult, Compressed
from .tokenizers import Tokenizer, get_tokenizer
from .verify import verify

# Codec preference order per block kind. Earlier codecs win ties.
_KIND_CODECS: dict[str, list[str]] = {
    "json": [
        "identity",
        "compact_json",
        "jsonl",
        "table",
        "toml",
        "yaml",
        "dict",
        "abbrev",
    ],
    "table": ["identity", "dict", "abbrev"],
    "jsonl": ["identity", "jsonl_table", "log_prefix", "dict", "abbrev"],
    "log": ["identity", "log_prefix", "dict", "abbrev"],
    "code": ["identity", "fenced_json", "log_prefix", "dict"],
    "text": ["identity", "log_prefix", "dict", "abbrev"],
    "blank": ["identity"],
}

_TRANSPORT = ["gzip", "lzma", "zstd", "brotli"]

MODES = ("direct", "hybrid", "transport")


def _codec_names(kind: str, mode: str) -> list[str]:
    names = _KIND_CODECS.get(kind, _KIND_CODECS["text"])
    if mode == "transport":
        names = names + _TRANSPORT
    return names


def _score(
    encoding: Any, tokens: int, mode: str, lambda_: float, hint_tokens: int
) -> float:
    if mode == "transport":
        return float(len(encoding.text.encode("utf-8")))
    return tokens * (1.0 + lambda_ * encoding.risk) + hint_tokens


def optimize_block(raw: str, kind: str, ctx: Context) -> BlockResult:
    best: BlockResult | None = None
    for name in _codec_names(kind, ctx.mode):
        if name in ctx.exclude:
            continue
        codec = get_codec(name)
        if not codec.available():
            continue
        if ctx.mode != "transport" and not codec.direct:
            continue
        try:
            encoding = codec.encode(raw, ctx)
        except Exception:
            encoding = None
        if encoding is None:
            continue
        if not verify(raw, encoding, codec, ctx.strict):
            continue

        tokens = ctx.tokens(encoding.text)
        score = _score(
            encoding, tokens, ctx.mode, ctx.lambda_, codec.hint_tokens
        )
        if best is None or score < best.score:
            best = BlockResult(kind, encoding, tokens, score)

    if best is None:
        # Identity is always lossless; this only guards against a codec bug.
        codec = get_codec("identity")
        encoding = codec.encode(raw, ctx)
        assert encoding is not None
        best = BlockResult(kind, encoding, ctx.tokens(raw), float(ctx.tokens(raw)))
    return best


def compress(
    text: str,
    *,
    tokenizer: str | Tokenizer = "auto",
    mode: str = "hybrid",
    adaptive: bool = True,
    lambda_: float = 0.5,
    strict: bool = False,
    min_savings: int = 8,
    max_terms: int = 64,
    exclude: set[str] | frozenset[str] | None = None,
) -> Compressed:
    """Compress ``text`` losslessly and return payload + manifest + stats."""

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    tok = tokenizer if isinstance(tokenizer, Tokenizer) else get_tokenizer(tokenizer)
    ctx = Context(
        tokenizer=tok,
        lambda_=lambda_,
        min_savings=min_savings,
        max_terms=max_terms,
        mode=mode,
        strict=strict,
        exclude=frozenset(exclude or ()),
    )

    original_tokens = ctx.tokens(text)
    blocks = split_document(text) if adaptive else ([Block("text", text)] if text else [])
    results = [optimize_block(block.raw, block.kind, ctx) for block in blocks]

    body = "".join(result.encoding.text for result in results)
    tokens = ctx.tokens(body)
    manifest = {
        "v": 1,
        "m": mode,
        "t": tok.name,
        "b": [
            [r.encoding.format, r.encoding.meta, len(r.encoding.text)]
            for r in results
        ],
        "ob": [len(block.raw) for block in blocks],
        "ot": original_tokens,
        "ct": tokens,
    }
    return Compressed(
        text=body,
        manifest=manifest,
        mode=mode,
        tokenizer=tok.name,
        tokens=tokens,
        original_tokens=original_tokens,
        blocks=results,
    )


def decompress(text: str, manifest: dict[str, Any] | None = None) -> str:
    """Decode a payload, either with an explicit manifest or a TR1: header."""

    if manifest is None:
        body, manifest = unwrap(text)
    else:
        body = text
    return decode_blocks(body, manifest)


def inspect_candidates(
    text: str,
    *,
    tokenizer: str | Tokenizer = "auto",
    mode: str = "hybrid",
    strict: bool = False,
    exclude: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Score every applicable codec on the whole document (no adaptivity)."""

    tok = tokenizer if isinstance(tokenizer, Tokenizer) else get_tokenizer(tokenizer)
    ctx = Context(
        tokenizer=tok, mode=mode, strict=strict, exclude=frozenset(exclude or ())
    )
    rows: list[dict[str, Any]] = []
    for codec in all_codecs():
        if codec.name in ctx.exclude:
            continue
        if not codec.available():
            continue
        if mode != "transport" and not codec.direct:
            continue
        try:
            encoding = codec.encode(text, ctx)
        except Exception:
            encoding = None
        if encoding is None:
            rows.append(
                {
                    "format": codec.name,
                    "tokens": None,
                    "bytes": None,
                    "risk": codec.risk,
                    "lossless": False,
                    "reason": "not applicable",
                }
            )
            continue
        lossless = verify(text, encoding, codec, strict)
        tokens = ctx.tokens(encoding.text) if lossless else None
        rows.append(
            {
                "format": codec.name,
                "tokens": tokens,
                "bytes": len(encoding.text.encode("utf-8")) if lossless else None,
                "risk": codec.risk,
                "lossless": lossless,
                "reason": "" if lossless else "round-trip mismatch",
                "preview": encoding.text[:160],
            }
        )
    if mode == "transport":
        rows.sort(key=lambda row: (row["bytes"] is None, row["bytes"] or 0))
    else:
        rows.sort(key=lambda row: (row["tokens"] is None, row["tokens"] or 0))
    return rows
