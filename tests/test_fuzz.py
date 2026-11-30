from __future__ import annotations

import json
import random
import unittest

from tokenreducer import compress

_KEYS = ['a', 'a b', 'x|y', 'q"z', 'n\nk', 'ü', '0', 'key=value', 'back\\slash']
_STRINGS = [
    "",
    "plain",
    "a|b",
    "line\nbreak",
    'quote"inside',
    "back\\slash",
    "Grüße",
    "日本語",
    "  padded  ",
    "@0=not-a-reference",
    "§ already there",
]


def _scalar(rng: random.Random):
    kind = rng.randrange(5)
    if kind == 0:
        return rng.choice(_STRINGS)
    if kind == 1:
        return rng.randint(-10**6, 10**6)
    if kind == 2:
        return round(rng.uniform(-1000, 1000), 3)
    if kind == 3:
        return rng.choice([True, False])
    return None


def _value(rng: random.Random, depth: int = 0):
    if depth >= 3:
        return _scalar(rng)
    kind = rng.randrange(6)
    if kind == 0:
        return {rng.choice(_KEYS): _value(rng, depth + 1) for _ in range(rng.randrange(1, 5))}
    if kind == 1:
        return [_value(rng, depth + 1) for _ in range(rng.randrange(0, 5))]
    return _scalar(rng)


class FuzzTests(unittest.TestCase):
    def test_random_json_roundtrip(self) -> None:
        rng = random.Random(20261130)
        for iteration in range(60):
            data = _value(rng)
            for indent in (None, 2):
                raw = json.dumps(data, ensure_ascii=False, indent=indent)
                with self.subTest(iteration=iteration, indent=indent):
                    result = compress(raw, tokenizer="heuristic")
                    self.assertTrue(
                        result.matches(raw),
                        f"failed for {raw[:200]!r} via {result.formats()}",
                    )

    def test_random_prose_roundtrip(self) -> None:
        rng = random.Random(42)
        prefixes = [
            "The University of Hannover ",
            "2026-11-30T12:00:01Z INFO service=search ",
            "§ marker already present ",
            "plain ",
        ]
        for iteration in range(40):
            lines = []
            for _ in range(rng.randrange(3, 30)):
                prefix = rng.choice(prefixes)
                lines.append(prefix + rng.choice(_STRINGS).replace("\n", " "))
            raw = "\n".join(lines) + ("\n" if rng.random() < 0.5 else "")
            with self.subTest(iteration=iteration):
                result = compress(raw, tokenizer="heuristic")
                self.assertTrue(result.matches(raw), result.formats())

    def test_random_jsonl_roundtrip(self) -> None:
        rng = random.Random(7)
        for iteration in range(30):
            rows = [
                {
                    "id": i,
                    "name": rng.choice(_STRINGS),
                    "value": _scalar(rng),
                }
                for i in range(rng.randrange(2, 20))
            ]
            raw = "\n".join(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                for row in rows
            ) + "\n"
            with self.subTest(iteration=iteration):
                result = compress(raw, tokenizer="heuristic")
                self.assertTrue(result.matches(raw), result.formats())

    def test_random_json_embedded_in_prose(self) -> None:
        rng = random.Random(99)
        for iteration in range(30):
            payload = json.dumps(_value(rng), ensure_ascii=False, indent=2)
            raw = (
                "# Report\n\nThe record below is relevant.\n\n"
                + payload
                + "\n\nThe record above is relevant.\n"
            )
            with self.subTest(iteration=iteration):
                result = compress(raw, tokenizer="heuristic")
                self.assertTrue(result.matches(raw), result.formats())


if __name__ == "__main__":
    unittest.main()
