"""Dictionary compression.

Repeated lines, phrases and long words are replaced by short references::

    @0=The University of Hannover
    @0 offers research.
    @0 provides education.

The legend is inline so a direct-mode LLM can resolve references itself. The
reference prefix is chosen to be absent from the payload, which makes decoding
unambiguous.
"""

from __future__ import annotations

import re
from typing import Any

from ..model import Encoding
from ._refs import alternation, candidate_terms, choose_prefix, pick_terms
from .base import Codec


class DictionaryCodec(Codec):
    name = "dict"
    risk = 0.22
    hint = "@0=... defines a reference."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        prefix = choose_prefix(raw)
        if prefix is None:
            return None

        terms = pick_terms(
            raw,
            candidate_terms(raw),
            max_terms=ctx.max_terms,
            min_char_savings=16,
            ref_len=len(prefix) + 2,
            score_fn=lambda term, count: (
                count * ctx.tokens(term)
                - count * ctx.tokens(f"{prefix}0")
                - ctx.tokens(f"{prefix}0={term}")
                - 2
            ),
            min_score=ctx.min_savings,
        )
        if not terms:
            return None

        refs = {term: f"{prefix}{i}" for i, term in enumerate(terms)}
        legend = "\n".join(f"{refs[term]}={term}" for term in terms)
        body = alternation(terms).sub(lambda m: refs[m.group(0)], raw)
        text = legend + "\n" + body

        if ctx.tokens(text) >= ctx.tokens(raw) - ctx.min_savings:
            return None
        return Encoding(self.name, text, {"p": prefix}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        prefix = meta.get("p", "@")
        legend: dict[str, str] = {}
        lines = text.split("\n")
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)=(.*)$")
        i = 0
        while i < len(lines):
            match = pattern.match(lines[i])
            if not match:
                break
            legend[match.group(1)] = match.group(2)
            i += 1

        body = "\n".join(lines[i:])
        if not legend:
            return text
        ref_pattern = re.compile(rf"{re.escape(prefix)}(\d+)")
        return ref_pattern.sub(
            lambda m: legend.get(m.group(1), m.group(0)), body
        )
