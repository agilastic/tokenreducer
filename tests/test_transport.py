from __future__ import annotations

import unittest

from tokenreducer import compress, decompress, unpack
from tokenreducer.envelope import pack
from tokenreducer.samples import CONFIG_JSON, LOGS_TXT, PEOPLE_JSON


class TransportTests(unittest.TestCase):
    def test_transport_mode_roundtrip(self) -> None:
        for name, text in (
            ("people", PEOPLE_JSON),
            ("config", CONFIG_JSON),
            ("logs", LOGS_TXT),
        ):
            with self.subTest(sample=name):
                result = compress(text, tokenizer="heuristic", mode="transport")
                self.assertTrue(result.matches(text))
                self.assertEqual(decompress(result.embedded()), result.decode())

    def test_pack_algorithms(self) -> None:
        result = compress(PEOPLE_JSON, tokenizer="heuristic")
        for algo in ("gzip", "lzma"):
            with self.subTest(algo=algo):
                data = pack(result.text, result.manifest, algo)
                self.assertTrue(data.startswith(b"TRB1:"))
                text, manifest = unpack(data)
                self.assertEqual(decompress(text, manifest), result.decode())

    def test_pack_unknown_algorithm(self) -> None:
        result = compress("hello", tokenizer="heuristic")
        with self.assertRaises(ValueError):
            pack(result.text, result.manifest, "nope")


if __name__ == "__main__":
    unittest.main()
