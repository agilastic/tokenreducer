"""Configuration passed to codecs during encoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .tokenizers import Tokenizer, get_tokenizer


@dataclass
class Context:
    tokenizer: Tokenizer = field(default_factory=lambda: get_tokenizer("auto"))
    lambda_: float = 0.5
    min_savings: int = 8
    max_terms: int = 64
    mode: str = "hybrid"
    strict: bool = False
    exclude: frozenset[str] = frozenset()

    def tokens(self, text: str) -> int:
        return self.tokenizer.count(text)

    def hint_tokens(self, codec: Any) -> int:
        """Cost of the instruction needed to interpret ``codec``'s payload."""

        hint = getattr(codec, "hint", "")
        return self.tokens(hint) if hint else 0
