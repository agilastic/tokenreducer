"""Token counters used to score candidate representations.

The optimizer never assumes a particular tokenizer: every candidate is scored
with the tokenizer that will actually consume the payload. Three implementations
are provided:

* :class:`TiktokenTokenizer` -- exact OpenAI BPE (optional dependency).
* :class:`HFTokenizer`      -- exact HuggingFace tokenizer (optional).
* :class:`HeuristicTokenizer` -- dependency-free approximation.

``get_tokenizer("auto")`` prefers tiktoken and silently falls back to the
heuristic counter when it is not installed.
"""

from __future__ import annotations

import re
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")
_WS_RE = re.compile(r"\s+")


class Tokenizer:
    """Base class with a small memoisation cache."""

    name = "base"

    def __init__(self) -> None:
        self._cache: dict[str, int] = {}

    def count(self, text: str) -> int:
        if not text:
            return 0
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        n = self._count(text)
        if len(self._cache) < 50_000 and len(text) < 200_000:
            self._cache[text] = n
        return n

    def _count(self, text: str) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} {self.name}>"


class CharTokenizer(Tokenizer):
    """One token per character. Useful for byte/char budgets and tests."""

    name = "chars"

    def _count(self, text: str) -> int:
        return len(text)


class HeuristicTokenizer(Tokenizer):
    """Dependency-free BPE approximation.

    Words up to 7 characters count as one token, longer words are split into
    ~4-character pieces. Numbers longer than 3 digits are split into ~3-digit
    pieces. Punctuation counts individually. This tracks cl100k/o200k closely
    enough to rank candidates, without pretending to be exact.
    """

    name = "heuristic"

    def _count(self, text: str) -> int:
        total = 0
        for match in _WORD_RE.finditer(text):
            s = match.group()
            if s[0].isalpha():
                total += 1 if len(s) <= 7 else (len(s) + 3) // 4
            elif s[0].isdigit():
                total += 1 if len(s) <= 3 else (len(s) + 2) // 3
            else:
                total += 1
        # Real BPE tokenizers spend tokens on newlines and indentation. A
        # single space is usually folded into the following word token, so it
        # is only counted when it appears in a longer run.
        for match in _WS_RE.finditer(text):
            run = match.group()
            if "\n" in run:
                total += run.count("\n")
                remainder = run.replace("\n", "")
                if remainder:
                    total += (len(remainder) + 3) // 4
            elif run.startswith("\t"):
                total += len(run)
            elif len(run) >= 2:
                total += (len(run) + 3) // 4
        return total


class TiktokenTokenizer(Tokenizer):
    """Exact tokenizer from ``tiktoken``."""

    def __init__(self, encoding: str = "cl100k_base") -> None:
        super().__init__()
        import tiktoken

        self.name = encoding
        try:
            self._enc = tiktoken.get_encoding(encoding)
        except ValueError:
            self._enc = tiktoken.encoding_for_model(encoding)
            self.name = self._enc.name

    def _count(self, text: str) -> int:
        return len(self._enc.encode_ordinary(text))


class HFTokenizer(Tokenizer):
    """Exact tokenizer from ``transformers``."""

    def __init__(self, model: str) -> None:
        super().__init__()
        from transformers import AutoTokenizer

        self.name = f"hf:{model}"
        self._tok = AutoTokenizer.from_pretrained(model, use_fast=True)

    def _count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))


def get_tokenizer(spec: Any = "auto") -> Tokenizer:
    """Resolve a tokenizer specification.

    Accepted values: ``"auto"``, ``"heuristic"``, ``"chars"``, a tiktoken
    encoding name (``cl100k_base``, ``o200k_base``, ...), an OpenAI model name
    (``gpt-4o``), or ``"hf:<model>"``.
    """

    if isinstance(spec, Tokenizer):
        return spec
    spec = (spec or "auto").strip()

    if spec == "chars":
        return CharTokenizer()
    if spec == "heuristic":
        return HeuristicTokenizer()
    if spec.startswith("hf:"):
        try:
            return HFTokenizer(spec[3:])
        except ImportError as exc:
            raise ValueError(
                "HuggingFace tokenizers require the 'transformers' package: "
                "pip install 'tokenreducer[hf]'"
            ) from exc

    if spec in ("auto", "default"):
        try:
            return TiktokenTokenizer("cl100k_base")
        except Exception:
            return HeuristicTokenizer()

    try:
        return TiktokenTokenizer(spec)
    except ImportError as exc:
        raise ValueError(
            "exact token counts require the 'tiktoken' package: "
            "pip install 'tokenreducer[tiktoken]' (or use --tokenizer heuristic)"
        ) from exc
    except Exception as exc:  # pragma: no cover - depends on environment
        raise ValueError(
            f"unknown tokenizer {spec!r}; use 'auto', 'heuristic', 'chars', "
            f"a tiktoken encoding, or 'hf:<model>'"
        ) from exc
