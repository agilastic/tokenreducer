"""Accuracy harness: does the LLM answer as well on compressed input?

Token reduction is only useful if quality survives. This module compresses each
document in *direct* mode (the compressed text is what the model sees), asks the
same questions against the original and the compressed document, and reports
accuracy and token counts side by side.

Dataset format (JSONL, one document per line)::

    {"document": "...", "questions": [
        {"q": "Who founded it?", "answers": ["Ada", "Ada Lovelace"]}
    ]}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .optimizer import compress
from .tokenizers import Tokenizer, get_tokenizer

_PROMPT = """\
Answer the question using only the document. Be concise.

DOCUMENT:
{document}

QUESTION: {question}
ANSWER:"""

_SYSTEM = (
    "The document may use a compact representation: a table whose first row "
    "is the column header, a typed table (header cells look like name:s; "
    "s=string, n=number, b=bool, z=null, x=JSON; ~ means the key is absent), "
    "TOML, compact JSON or JSON Lines, or a legend where @0=... or @API=... "
    "defines a reference. Read it as the original data."
)


@dataclass
class Question:
    q: str
    answers: list[str]


@dataclass
class Document:
    text: str
    questions: list[Question] = field(default_factory=list)


def load_dataset(path: str) -> list[Document]:
    documents: list[Document] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            documents.append(
                Document(
                    text=row["document"],
                    questions=[
                        Question(item["q"], list(item.get("answers", [])))
                        for item in row.get("questions", [])
                    ],
                )
            )
    return documents


def _normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def matches(response: str, answers: list[str]) -> bool:
    haystack = _normalise(response)
    return any(_normalise(answer) in haystack for answer in answers if answer)


def _ask(llm: Any, document: str, question: str, system: str | None) -> str:
    return llm.complete(
        _PROMPT.format(document=document, question=question), system=system
    )


def evaluate(
    documents: list[Document],
    llm: Any,
    *,
    tokenizer: str | Tokenizer = "auto",
    mode: str = "direct",
    limit: int | None = None,
    system: str | None = _SYSTEM,
) -> dict[str, Any]:
    if mode == "transport":
        raise ValueError(
            "transport mode must be decoded before the LLM sees it, so it "
            "cannot be evaluated for direct reading; use 'direct' or 'hybrid'"
        )

    tok = tokenizer if isinstance(tokenizer, Tokenizer) else get_tokenizer(tokenizer)
    system_tokens = tok.count(system) if system else 0
    rows: list[dict[str, Any]] = []
    total = {"original": 0, "compressed": 0}
    correct = {"original": 0, "compressed": 0}
    input_original = 0
    input_compressed = 0
    prompt_overhead = 0
    hint_total = 0

    for index, document in enumerate(documents):
        if limit is not None and index >= limit:
            break
        result = compress(
            document.text, tokenizer=tok, mode=mode, adaptive=True
        )
        row = {
            "document": index,
            "original_tokens": result.original_tokens,
            "compressed_tokens": result.tokens,
            "hint_tokens": result.hint_tokens,
            "savings_pct": round(result.savings_pct, 2),
            "formats": result.formats(),
            "questions": [],
        }
        total["original"] += result.original_tokens
        total["compressed"] += result.tokens

        for question in document.questions:
            overhead = tok.count(
                _PROMPT.format(document="", question=question.q)
            )
            prompt_overhead += overhead
            base = system_tokens + overhead
            input_original += base + result.original_tokens
            # Without a system prompt the decoder hint is the only instruction
            # the compressed payload needs; with one, the system prompt is the
            # instruction and is already counted in ``base``.
            extra_hint = 0 if system else result.hint_tokens
            hint_total += extra_hint
            input_compressed += base + result.tokens + extra_hint

            original_answer = _ask(llm, document.text, question.q, system)
            compressed_answer = _ask(llm, result.text, question.q, system)
            original_ok = matches(original_answer, question.answers)
            compressed_ok = matches(compressed_answer, question.answers)
            correct["original"] += int(original_ok)
            correct["compressed"] += int(compressed_ok)
            row["questions"].append(
                {
                    "q": question.q,
                    "original_ok": original_ok,
                    "compressed_ok": compressed_ok,
                    "original_answer": original_answer,
                    "compressed_answer": compressed_answer,
                }
            )
        rows.append(row)

    asked = sum(len(row["questions"]) for row in rows)
    return {
        "mode": mode,
        "tokenizer": tok.name,
        "system_tokens": system_tokens,
        "prompt_overhead_tokens": prompt_overhead,
        "hint_tokens": hint_total,
        "documents": len(rows),
        "questions": asked,
        "original_tokens": total["original"],
        "compressed_tokens": total["compressed"],
        "savings_pct": (
            round(100 * (total["original"] - total["compressed"]) / total["original"], 2)
            if total["original"]
            else 0.0
        ),
        "net_savings_pct": (
            round(100 * (input_original - input_compressed) / input_original, 2)
            if input_original
            else 0.0
        ),
        "accuracy_original": (
            round(100 * correct["original"] / asked, 2) if asked else 0.0
        ),
        "accuracy_compressed": (
            round(100 * correct["compressed"] / asked, 2) if asked else 0.0
        ),
        "rows": rows,
    }
