"""Shared helpers for dictionary-style codecs."""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

# Prefix characters tried in order. The first one absent from the payload is
# used, which guarantees that generated references cannot collide with user
# content.
PREFIXES = ("@", "§", "¤", "¶", "~", "^", "¦", "‡", "@@", "§§", "¤¤", "¶¶")

_STOPWORDS = {
    "the", "of", "and", "for", "to", "in", "on", "at", "a", "an",
    "de", "la", "und", "der", "die", "das", "le", "les", "des",
}


def choose_prefix(raw: str) -> str | None:
    for prefix in PREFIXES:
        if prefix not in raw:
            return prefix
    return None


def candidate_terms(
    raw: str,
    *,
    ngrams: tuple[int, ...] = (3, 4, 5),
    min_phrase: int = 12,
    max_phrase: int = 160,
    min_word: int = 12,
    include_lines: bool = True,
    max_words: int = 25_000,
) -> Counter[str]:
    """Collect candidate repeated strings: lines, long words, word n-grams."""

    counts: Counter[str] = Counter()

    if include_lines:
        for line in raw.split("\n"):
            stripped = line.strip()
            if 8 <= len(stripped) <= 240:
                counts[stripped] += 1

    for word in re.findall(r"[A-Za-z0-9_./:@-]{%d,}" % min_word, raw):
        counts[word] += 1

    words = re.findall(r"\S+", raw)
    if len(words) <= max_words:
        for n in ngrams:
            for i in range(len(words) - n + 1):
                phrase = " ".join(words[i : i + n])
                if min_phrase <= len(phrase) <= max_phrase:
                    counts[phrase] += 1

    return counts


def pick_terms(
    raw: str,
    candidates: Counter[str],
    *,
    max_terms: int = 64,
    min_char_savings: int = 16,
    ref_len: int = 3,
    score_fn: Callable[[str, int], int] | None = None,
    min_score: int = 1,
    prefilter: int = 250,
) -> list[str]:
    """Greedy, non-overlapping selection.

    A cheap character-based estimate prefilters candidates. When ``score_fn`` is
    supplied (the dictionary/abbreviation codecs pass a tokenizer-based one),
    the best ``prefilter`` candidates are re-scored by real token savings.
    """

    scored: list[tuple[int, int, str]] = []
    for term, count in candidates.items():
        if count < 2 or "\n" in term or len(term) > 300:
            continue
        actual = raw.count(term)
        if actual < 2:
            continue
        savings = actual * (len(term) - ref_len) - (len(term) + ref_len + 1)
        if savings < min_char_savings:
            continue
        scored.append((savings, actual, term))

    scored.sort(key=lambda item: (-item[0], -len(item[2])))

    if score_fn is not None:
        rescored: list[tuple[int, int, str]] = []
        for _, actual, term in scored[:prefilter]:
            value = score_fn(term, actual)
            if value >= min_score:
                rescored.append((value, actual, term))
        scored = rescored
        scored.sort(key=lambda item: (-item[0], -len(item[2])))

    selected: list[str] = []
    for _, _, term in scored:
        if any(term in other or other in term for other in selected):
            continue
        selected.append(term)
        if len(selected) >= max_terms:
            break
    return selected


def acronym(term: str) -> str | None:
    words = re.findall(r"[A-Za-z0-9]+", term)
    if len(words) < 2:
        return None
    significant = [w for w in words if w.lower() not in _STOPWORDS] or words
    code = "".join(w[0].upper() for w in significant if w[0].isalnum())
    if 2 <= len(code) <= 6 and code.isalpha():
        return code
    return None


def alternation(terms: list[str]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile("|".join(re.escape(term) for term in ordered))
