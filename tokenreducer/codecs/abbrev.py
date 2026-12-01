"""Context-aware abbreviation.

Repeated multi-word phrases are replaced by a short acronym and defined once::

    @API=application programming interface
    The API returns an API response.

Acronyms are only accepted when they do not already occur in the payload, so
decoding is unambiguous.
"""

from __future__ import annotations

import re
from typing import Any

from ..model import Encoding
from ._refs import acronym, alternation, candidate_terms, choose_prefix, pick_terms
from .base import Codec


class AbbreviationCodec(Codec):
    name = "abbrev"
    risk = 0.28
    hint = "@API=... defines an acronym."

    def encode(self, raw: str, ctx: Any) -> Encoding | None:
        prefix = choose_prefix(raw)
        if prefix is None:
            return None

        terms = pick_terms(
            raw,
            candidate_terms(
                raw,
                include_lines=False,
                ngrams=(2, 3, 4),
                min_phrase=10,
                min_word=14,
            ),
            max_terms=min(ctx.max_terms, 48),
            min_char_savings=14,
            ref_len=4,
            score_fn=lambda term, count: (
                count * ctx.tokens(term)
                - count * ctx.tokens("ABCD")
                - ctx.tokens(f"{prefix}ABCD={term}")
                - 2
            ),
            min_score=ctx.min_savings,
        )

        refs: dict[str, str] = {}
        used: set[str] = set()
        for term in terms:
            base = acronym(term)
            if not base:
                continue
            if re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(base)}(?![A-Za-z0-9_])", raw
            ):
                continue
            code = base
            suffix = 2
            while code in used or re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])", raw
            ):
                code = f"{base}{suffix}"
                suffix += 1
            used.add(code)
            refs[term] = code

        if not refs:
            return None

        legend = "\n".join(f"{prefix}{code}={term}" for term, code in refs.items())
        body = alternation(list(refs)).sub(lambda m: refs[m.group(0)], raw)
        text = legend + "\n" + body

        if ctx.tokens(text) >= ctx.tokens(raw) - ctx.min_savings:
            return None
        return Encoding(self.name, text, {"p": prefix}, self.risk)

    def decode(self, text: str, meta: dict[str, Any]) -> str:
        prefix = meta.get("p", "@")
        lines = text.split("\n")
        mapping: dict[str, str] = {}
        i = 0
        marker = re.compile(rf"^{re.escape(prefix)}([A-Za-z][A-Za-z0-9]*)=")
        while i < len(lines):
            match = marker.match(lines[i])
            if not match:
                break
            rest = lines[i][len(prefix) :]
            code, _, term = rest.partition("=")
            mapping[code] = term
            i += 1

        body = "\n".join(lines[i:])
        if not mapping:
            return text
        codes = "|".join(
            re.escape(code) for code in sorted(mapping, key=len, reverse=True)
        )
        pattern = re.compile(rf"(?<![A-Za-z0-9_])({codes})(?![A-Za-z0-9_])")
        return pattern.sub(lambda m: mapping[m.group(1)], body)
