"""Configuration passed to codecs during encoding."""

from __future__ import annotations

from dataclasses import dataclass, field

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
