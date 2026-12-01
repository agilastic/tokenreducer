from __future__ import annotations

import json
import unittest

from tokenreducer import compress, decompress, inspect_candidates
from tokenreducer.adaptive import split_document
from tokenreducer.codecs import all_codecs
from tokenreducer.samples import (
    CONFIG_JSON,
    LOGS_TXT,
    MIXED_MD,
    PEOPLE_JSON,
    RAG_MD,
    SAMPLES,
    UNIVERSITY_TXT,
)
from tokenreducer.verify import equivalent


class RoundTripTests(unittest.TestCase):
    def test_samples_roundtrip_all_modes(self) -> None:
        for name, text in SAMPLES.items():
            for mode in ("direct", "hybrid"):
                with self.subTest(sample=name, mode=mode):
                    result = compress(text, tokenizer="heuristic", mode=mode)
                    self.assertTrue(
                        result.matches(text),
                        f"{name}/{mode} failed to round-trip: {result.formats()}",
                    )

    def test_embedded_roundtrip(self) -> None:
        for name, text in SAMPLES.items():
            with self.subTest(sample=name):
                result = compress(text, tokenizer="heuristic")
                payload = result.embedded()
                self.assertTrue(payload.startswith("TR1:"))
                self.assertTrue(result.matches(text))
                self.assertEqual(decompress(payload), result.decode())

    def test_non_adaptive_roundtrip(self) -> None:
        for name, text in SAMPLES.items():
            with self.subTest(sample=name):
                result = compress(text, tokenizer="heuristic", adaptive=False)
                self.assertTrue(result.matches(text))

    def test_strict_text_roundtrip(self) -> None:
        result = compress(UNIVERSITY_TXT, tokenizer="heuristic", strict=True)
        self.assertEqual(result.decode(), UNIVERSITY_TXT)

    def test_strict_json_roundtrip_is_byte_exact(self) -> None:
        result = compress(PEOPLE_JSON, tokenizer="heuristic", strict=True)
        self.assertEqual(result.decode(), PEOPLE_JSON)

    def test_empty_document(self) -> None:
        result = compress("", tokenizer="heuristic")
        self.assertEqual(result.text, "")
        self.assertEqual(result.decode(), "")
        self.assertEqual(result.original_tokens, 0)
        self.assertEqual(result.savings_pct, 0.0)

    def test_unicode_roundtrip(self) -> None:
        text = "Grüße aus München — 日本語のテキスト — emoji 🚀\n" * 4
        result = compress(text, tokenizer="heuristic")
        self.assertTrue(result.matches(text))

    def test_exclude_prevents_codec(self) -> None:
        result = compress(
            UNIVERSITY_TXT,
            tokenizer="heuristic",
            adaptive=False,
            exclude={"log_prefix", "abbrev"},
        )
        self.assertEqual(result.formats(), ["dict"])
        self.assertTrue(result.matches(UNIVERSITY_TXT))

    def test_compressed_is_not_larger_than_original(self) -> None:
        # identity is always a candidate, so the optimizer must never expand
        # the payload (risk penalty applies to risky codecs only).
        for name, text in SAMPLES.items():
            result = compress(text, tokenizer="heuristic")
            self.assertLessEqual(result.tokens, result.original_tokens, name)

    def test_net_tokens_never_expand(self) -> None:
        # The decoder hint is paid once per document. The document-level
        # fallback must keep payload + hint <= original.
        for name, text in SAMPLES.items():
            result = compress(text, tokenizer="heuristic")
            self.assertLessEqual(result.total_tokens, result.original_tokens, name)

    def test_non_adaptive_json_uses_json_codec(self) -> None:
        text = json.dumps({"a": 1, "b": [1, 2, 3], "c": {"d": 4}})
        result = compress(text, tokenizer="heuristic", adaptive=False)
        self.assertNotEqual(result.formats(), ["identity"])
        self.assertTrue(result.matches(text))

    def test_non_adaptive_markdown_table(self) -> None:
        table = (
            "| component | p50 | p95 | p99 | errors |\n"
            "|-----------|-----|-----|-----|--------|\n"
            "| search    | 120 | 890 | 4200 | 37 |\n"
            "| indexer   | 80  | 210 | 640  | 0  |\n"
            "| gateway   | 12  | 40  | 95   | 2  |\n"
        )
        result = compress(table, tokenizer="heuristic", adaptive=False)
        self.assertIn("md_table", result.formats())
        self.assertTrue(result.matches(table))

    def test_tiny_table_falls_back_to_identity(self) -> None:
        # Compaction saves 6 tokens but the decoder hint costs 11, so the
        # document-level fallback must keep the original.
        table = "| a | b |\n|---|---|\n| 1 | 2 |\n"
        result = compress(table, tokenizer="heuristic", adaptive=False)
        self.assertEqual(result.formats(), ["identity"])
        self.assertEqual(result.hint_tokens, 0)
        self.assertEqual(result.total_tokens, result.original_tokens)

    def test_crlf_jsonl_roundtrip(self) -> None:
        text = '{"a":1,"b":2}\r\n{"a":3,"b":4}\r\n'
        result = compress(text, tokenizer="heuristic")
        self.assertTrue(result.matches(text))

    def test_pretty_jsonl_is_one_block(self) -> None:
        rows = [{"id": i, "name": f"user{i}"} for i in range(6)]
        text = "\n".join(json.dumps(row, indent=2) for row in rows) + "\n"
        blocks = split_document(text)
        self.assertEqual([block.kind for block in blocks], ["jsonl"])
        result = compress(text, tokenizer="heuristic")
        self.assertTrue(result.matches(text))
        self.assertLess(result.tokens, result.original_tokens)

    def test_hint_is_counted_once_per_document(self) -> None:
        result = compress(PEOPLE_JSON, tokenizer="heuristic")
        self.assertGreater(result.hint_tokens, 0)
        self.assertEqual(
            result.total_tokens, result.tokens + result.hint_tokens
        )
        self.assertLessEqual(result.total_tokens, result.original_tokens)
        self.assertTrue(result.hints())
        self.assertEqual(result.stats()["hints"], result.hints())

    def test_heterogeneous_rows_use_table(self) -> None:
        rows = [
            {"id": 1, "name": "Alice", "email": "a@example.com"},
            {"id": 2, "name": "Bob"},
            {"id": 3, "email": "c@example.com", "active": True},
            {"id": 4, "name": "Dan", "active": False},
        ]
        text = json.dumps(rows)
        result = compress(text, tokenizer="heuristic")
        self.assertIn(result.formats()[0], {"table", "table_typed"})
        self.assertTrue(result.matches(text))
        self.assertLess(result.tokens, result.original_tokens)


class CodecTests(unittest.TestCase):
    def test_every_accepted_codec_roundtrips(self) -> None:
        samples = list(SAMPLES.values()) + [
            json.dumps({"a": [1, 2, 3], "b": {"c": None}}),
            json.dumps([{"x": "a|b", "y": "line\nbreak"}, {"x": "c", "y": "d"}]),
            '```json\n{\n  "a": 1,\n  "b": [1, 2]\n}\n```',
        ]
        for codec in all_codecs():
            if not codec.available():
                continue
            for text in samples:
                encoding = codec.encode(text, _ctx())
                if encoding is None:
                    continue
                with self.subTest(codec=codec.name, sample=text[:20]):
                    decoded = codec.decode(encoding.text, encoding.meta)
                    self.assertTrue(
                        equivalent(text, decoded),
                        f"{codec.name} did not round-trip",
                    )

    def test_table_escapes_delimiters_and_newlines(self) -> None:
        from tokenreducer.codecs.json_codec import TableCodec

        data = [
            {"key|pipe": "a|b", "nested": {"x": 1}, "text": "line\nbreak"},
            {"key|pipe": "c", "nested": [1, 2], "text": "plain"},
        ]
        raw = json.dumps(data)
        codec = TableCodec()
        encoding = codec.encode(raw, _ctx())
        self.assertIsNotNone(encoding)
        assert encoding is not None
        self.assertEqual(json.loads(codec.decode(encoding.text, encoding.meta)), data)

    def test_toml_rejects_unrepresentable(self) -> None:
        from tokenreducer.codecs.toml_codec import TomlCodec

        codec = TomlCodec()
        self.assertIsNone(codec.encode("[1, 2, 3]", _ctx()))
        self.assertIsNone(codec.encode('{"a": null}', _ctx()))
        encoding = codec.encode(CONFIG_JSON, _ctx())
        self.assertIsNotNone(encoding)
        assert encoding is not None
        self.assertEqual(
            json.loads(codec.decode(encoding.text, encoding.meta)),
            json.loads(CONFIG_JSON),
        )

    def test_dictionary_uses_inline_legend(self) -> None:
        result = compress(UNIVERSITY_TXT, tokenizer="heuristic", adaptive=False)
        self.assertIn(result.formats()[0], {"dict", "abbrev", "log_prefix"})
        self.assertTrue(result.matches(UNIVERSITY_TXT))

    def test_log_prefix_roundtrip(self) -> None:
        from tokenreducer.codecs.logs import LogPrefixCodec

        codec = LogPrefixCodec()
        encoding = codec.encode(LOGS_TXT, _ctx())
        self.assertIsNotNone(encoding)
        assert encoding is not None
        self.assertEqual(codec.decode(encoding.text, encoding.meta), LOGS_TXT)

    def test_yaml_if_available(self) -> None:
        from tokenreducer.codecs.yaml_codec import YamlCodec

        codec = YamlCodec()
        if not codec.available():
            self.skipTest("PyYAML not installed")
        encoding = codec.encode(CONFIG_JSON, _ctx())
        self.assertIsNotNone(encoding)
        assert encoding is not None
        self.assertEqual(
            json.loads(codec.decode(encoding.text, encoding.meta)),
            json.loads(CONFIG_JSON),
        )


class AdaptiveTests(unittest.TestCase):
    def test_blocks_are_contiguous(self) -> None:
        for text in (RAG_MD, LOGS_TXT, PEOPLE_JSON, "", "plain text"):
            blocks = split_document(text)
            self.assertEqual("".join(block.raw for block in blocks), text)

    def test_json_document_is_one_block(self) -> None:
        blocks = split_document(PEOPLE_JSON)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].kind, "json")

    def test_markdown_has_mixed_blocks(self) -> None:
        kinds = {block.kind for block in split_document(RAG_MD)}
        self.assertIn("table", kinds)
        self.assertIn("text", kinds)

    def test_fenced_json_is_detected(self) -> None:
        blocks = split_document(MIXED_MD)
        self.assertIn("code", {block.kind for block in blocks})
        result = compress(MIXED_MD, tokenizer="heuristic")
        self.assertIn("fenced_json", result.formats())
        self.assertTrue(result.matches(MIXED_MD))

    def test_logs_are_detected(self) -> None:
        blocks = split_document(LOGS_TXT)
        self.assertEqual(blocks[0].kind, "log")


class InspectTests(unittest.TestCase):
    def test_inspect_marks_identity_lossless(self) -> None:
        rows = inspect_candidates(CONFIG_JSON, tokenizer="heuristic")
        identity = next(row for row in rows if row["format"] == "identity")
        self.assertTrue(identity["lossless"])
        self.assertIsNotNone(identity["tokens"])
        toml = next(row for row in rows if row["format"] == "toml")
        self.assertTrue(toml["lossless"])
        self.assertLess(toml["tokens"], identity["tokens"])

    def test_inspect_sorts_by_risk_adjusted_score(self) -> None:
        rows = inspect_candidates(CONFIG_JSON, tokenizer="heuristic")
        scores = [row["score"] for row in rows if row["score"] is not None]
        self.assertEqual(scores, sorted(scores))
        self.assertIn("hint_tokens", rows[0])
        self.assertIn("net_score", rows[0])

    def test_inspect_top_matches_non_adaptive_choice(self) -> None:
        text = json.dumps({"a": 1, "b": [1, 2, 3], "c": {"d": 4}})
        rows = inspect_candidates(text, tokenizer="heuristic", mode="direct")
        chosen = compress(text, tokenizer="heuristic", mode="direct", adaptive=False)
        best = next(row for row in rows if row["score"] is not None)
        # The document-level hint can make a marginal codec fall back to
        # identity, but the top row must never be worse than identity.
        self.assertLessEqual(best["score"], chosen.original_tokens)
        if chosen.formats() != ["identity"]:
            self.assertEqual(best["format"], chosen.formats()[0])


def _ctx():
    from tokenreducer.context import Context

    return Context(tokenizer=_heuristic(), mode="hybrid")


def _heuristic():
    from tokenreducer.tokenizers import HeuristicTokenizer

    return HeuristicTokenizer()


if __name__ == "__main__":
    unittest.main()
