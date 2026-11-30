"""tokenreducer -- lossless, tokenizer-aware compression for LLM inputs.

Quick start::

    from tokenreducer import compress, decompress

    result = compress(text, mode="hybrid")
    print(result.text)          # what the LLM sees
    print(result.savings_pct)   # token reduction
    assert result.decode() == text   # lossless (JSON compared semantically)
"""

from __future__ import annotations

from .context import Context
from .envelope import decode_blocks, pack, unpack, unwrap, wrap
from .evaluate import Document, Question, evaluate, load_dataset, matches
from .model import Block, BlockResult, Compressed, Encoding
from .optimizer import compress, decompress, inspect_candidates
from .tokenizers import (
    CharTokenizer,
    HeuristicTokenizer,
    HFTokenizer,
    TiktokenTokenizer,
    Tokenizer,
    get_tokenizer,
)
from .verify import equivalent, verify

__version__ = "0.1.0"

__all__ = [
    "Block",
    "BlockResult",
    "CharTokenizer",
    "Compressed",
    "Context",
    "Document",
    "Encoding",
    "HFTokenizer",
    "HeuristicTokenizer",
    "Question",
    "TiktokenTokenizer",
    "Tokenizer",
    "__version__",
    "compress",
    "decode_blocks",
    "decompress",
    "equivalent",
    "evaluate",
    "get_tokenizer",
    "inspect_candidates",
    "load_dataset",
    "matches",
    "pack",
    "unpack",
    "unwrap",
    "verify",
    "wrap",
]
