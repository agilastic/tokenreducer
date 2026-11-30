"""End-to-end demo: inspect, compress, verify and decode.

Run from the repository root:

    python examples/demo.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from tokenreducer import compress, decompress, inspect_candidates
from tokenreducer.samples import CONFIG_JSON, PEOPLE_JSON, UNIVERSITY_TXT


def show(title: str, text: str) -> None:
    print(f"\n=== {title} ===")
    print("candidates (whole document, heuristic tokenizer):")
    for row in inspect_candidates(text, tokenizer="heuristic")[:6]:
        tokens = "-" if row["tokens"] is None else row["tokens"]
        print(f"  {row['format']:<14} {tokens:>6} tokens  lossless={row['lossless']}")

    result = compress(text, tokenizer="heuristic")
    print(
        f"\nchosen: {', '.join(result.formats())} | "
        f"{result.original_tokens} -> {result.tokens} tokens "
        f"({result.savings_pct:.1f}% saved)"
    )
    print("payload preview:")
    preview = result.text.splitlines()[:6]
    for line in preview:
        print("  " + line[:100])
    if len(result.text.splitlines()) > len(preview):
        print("  ...")

    assert result.matches(text), "round-trip failed"
    assert decompress(result.embedded()) == result.decode()
    print("round-trip: OK")


if __name__ == "__main__":
    show("JSON array of objects", PEOPLE_JSON)
    show("Nested configuration", CONFIG_JSON)
    show("Repeated prose", UNIVERSITY_TXT)
