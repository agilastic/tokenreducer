from __future__ import annotations

import unittest

from tokenreducer.tokenizers import (
    CharTokenizer,
    HeuristicTokenizer,
    Tokenizer,
    get_tokenizer,
)


class TokenizerTests(unittest.TestCase):
    def test_chars(self) -> None:
        tok = CharTokenizer()
        self.assertEqual(tok.count("hello"), 5)
        self.assertEqual(tok.count(""), 0)

    def test_heuristic_is_monotonic(self) -> None:
        tok = HeuristicTokenizer()
        self.assertLess(tok.count("hello"), tok.count("hello world"))
        self.assertGreater(tok.count("a" * 40), 1)

    def test_cache_returns_same(self) -> None:
        tok = HeuristicTokenizer()
        text = "the quick brown fox jumps over the lazy dog"
        self.assertEqual(tok.count(text), tok.count(text))

    def test_auto_returns_tokenizer(self) -> None:
        tok = get_tokenizer("auto")
        self.assertIsInstance(tok, Tokenizer)
        self.assertGreater(tok.count("hello world"), 0)

    def test_explicit_heuristic(self) -> None:
        self.assertIsInstance(get_tokenizer("heuristic"), HeuristicTokenizer)

    def test_unknown_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_tokenizer("definitely-not-a-tokenizer")


if __name__ == "__main__":
    unittest.main()
