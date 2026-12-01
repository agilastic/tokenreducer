# tokenreducer

**Lossless, tokenizer-aware compression for LLM inputs.**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![Core dependencies none](https://img.shields.io/badge/core%20dependencies-none-brightgreen)

`tokenreducer` does not hard-code “JSON becomes TOML” or “text becomes a
dictionary”. It generates several candidate representations, rejects any that
do not round-trip, counts the survivors with the tokenizer that will actually
consume the payload, and keeps the cheapest one.

That matters because the best format depends on the data and the model:

- a 60-row JSON array is cheapest as a **typed table** with one header row;
- a nested config can be cheaper as **TOML** or as **compact JSON**, depending
  on the tokenizer and the key names;
- a log file is cheapest as a **prefix-extracted** block;
- prose with repeated phrases is cheapest as a **dictionary** or
  **abbreviation**;
- sometimes plain text is already optimal.

> **No model, no API key, no network calls.** Compression, inspection and
> benchmarking are fully offline. Only the optional `eval` command contacts a
> model, because measuring comprehension requires one.

## Contents

- [Why another compressor?](#why-another-compressor)
- [Quick start](#quick-start)
- [Benchmarks](#benchmarks)
- [Modes](#modes)
- [How it works](#how-it-works)
- [Codecs](#codecs)
- [Adaptive block compression](#adaptive-block-compression)
- [Cost model and guarantees](#cost-model-and-guarantees)
- [Understanding the numbers](#understanding-the-numbers)
- [Losslessness](#losslessness)
- [CLI reference](#cli-reference)
- [Python API](#python-api)
- [Evaluating comprehension](#evaluating-comprehension)
- [Install](#install)
- [Project layout](#project-layout)
- [Development](#development)
- [Limitations](#limitations)
- [FAQ](#faq)
- [Roadmap](#roadmap)
- [Inspiration](#inspiration)
- [License](#license)

---

## Why another compressor?

General-purpose compressors such as gzip optimise **bytes**. LLM APIs charge
for **tokens**, and a byte-smaller payload can be token-larger. Base64-encoded
gzip is usually *worse* for input tokens and is not readable by the model.

`tokenreducer` optimises the thing you actually pay for:

| Tool | Optimises | Model-readable | Reversible |
|---|---|---|---|
| gzip / zstd | bytes | no | yes |
| prompt truncation | tokens | partly | **no** |
| `tokenreducer` direct/hybrid | tokens | yes | yes (JSON data-level) |

It also answers a question that assumptions cannot: **which representation is
cheapest for this tokenizer and this document?** The answer is measured, not
guessed.

---

## Quick start

### Install

The core package has zero dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

> If `pip install -e .` fails with `externally-managed-environment`, you are
> using a Homebrew/system Python. Use the virtualenv above rather than
> `--break-system-packages`.

Optional extras are listed in [Install](#install).

### CLI in 30 seconds

```bash
# Compress stdin, print the payload to stdout and stats to stderr.
printf '{"a":1,"b":[1,2,3]}\n' | tokenreducer compress --tokenizer heuristic
```

```text
a = 1
b = [1, 2, 3]
20 -> 14 tokens (30.0% payload) | 1 block(s): toml
```

```bash
# Compare every codec on one document.
tokenreducer inspect data.json --tokenizer cl100k_base

# Run the built-in sample suite.
tokenreducer bench --tokenizer heuristic
```

### Whole files

Pass a path instead of stdin. Keep the manifest as a sidecar:

```bash
# A complete JSONL file from this repository.
tokenreducer compress examples/eval.jsonl --tokenizer heuristic \
  --manifest /tmp/eval.manifest.json -o /tmp/eval.min
# 345 -> 293 tokens (15.1% payload) | net 316 (8.4% after hint) | 1 block(s): jsonl_typed_table

tokenreducer decompress /tmp/eval.min \
  --manifest /tmp/eval.manifest.json -o /tmp/eval.restored.jsonl
```

The restored JSONL has the same records; only formatting is canonicalised.
Add `--strict` if you need a byte-identical file.

Or make the payload self-contained with `--embed`:

```bash
tokenreducer compress data.jsonl --embed -o data.tr1
tokenreducer decompress data.tr1 -o data.restored.jsonl
```

Structured and repetitive files compress best. A complete 40-line
repeated-prose file (1520 heuristic tokens) became **87 tokens** with
`log_prefix` — 94.3% payload, 93.2% net — and `--strict` restored it
byte-for-byte. Plain prose such as this README gains much less; the optimizer
falls back to `identity` where compression would not pay for itself.

### Python in 30 seconds

```python
from tokenreducer import compress

text = '{"users":[{"id":1,"name":"Ada"},{"id":2,"name":"Grace"}]}'
result = compress(text, tokenizer="heuristic")

print(result.text)               # what the model reads
print(result.net_savings_pct)    # saving after the decoder hint
assert result.matches(text)      # lossless
```

To decode later, keep `result.manifest` as a sidecar:

```python
from tokenreducer import decompress

original = decompress(result.text, result.manifest)
```

A complete file works the same way:

```python
import json
from pathlib import Path

from tokenreducer import compress, decompress

source = Path("data.jsonl").read_text(encoding="utf-8")
result = compress(source, tokenizer="heuristic", strict=False)
assert result.matches(source)

Path("data.min").write_text(result.text, encoding="utf-8")
Path("data.manifest.json").write_text(
    json.dumps(result.manifest), encoding="utf-8"
)
restored = decompress(result.text, result.manifest)
assert restored == result.decode()
```

---

## Benchmarks

Built-in samples with the dependency-free heuristic tokenizer:

```text
$ tokenreducer bench
sample              original   payload  payload%    net%  formats
--------------------------------------------------------------------------------
university.txt           137        99     27.7%   16.1%  log_prefix
people.json             4800      1465     69.5%   69.0%  table_typed
config.json              320       194     39.4%   39.4%  toml
events.jsonl            3860      1622     58.0%   57.4%  jsonl_typed_table
logs.txt                 585       497     15.0%   12.3%  log_prefix
rag.md                   233       194     16.7%   12.0%  identity, ..., md_table, ...
mixed.md                 292       275      5.8%    5.8%  identity, ..., toml, ..., fenced_json, ...
--------------------------------------------------------------------------------
total                  10227      4346     57.5%   56.6%
```

With `cl100k_base` the same samples go **`7222 -> 3889`** (46.2% payload,
45.1% net). Results depend on the tokenizer and its version; run the bench with
the tokenizer your model uses.

`payload%` ignores the decoder hint. `net%` charges each distinct format’s hint
once per document. See [Understanding the numbers](#understanding-the-numbers).

### Why measure instead of assuming?

For `config.json`:

```text
cl100k_base:  compact_json 133 tokens   toml 161 tokens
heuristic:    compact_json 234 tokens   toml 194 tokens
```

The winner flips. `tokenreducer` measures both and picks per document, per
block, and per tokenizer.

---

## Modes

| Mode | Payload read by model | Optimises | Use when |
|---|---|---|---|
| `direct` | yes, as-is | input tokens | you send compressed text to the model |
| `hybrid` (default) | yes, as-is | input tokens | same as direct, with the full codec set |
| `transport` | no, decode first | bytes | storage, bandwidth, or reversible archives |

### Direct — reduce LLM input tokens

The compressed text is what the model reads. No decoder runs between the
compressor and the model.

```python
from tokenreducer import compress

result = compress(document, tokenizer="cl100k_base", mode="direct")
llm_input = result.text          # send this
print(result.net_savings_pct)    # payload saving after the decoder hint
```

Formats must remain interpretable: tables, TOML, compact JSON, dictionaries
with an inline legend, abbreviations with an inline legend.

### Hybrid — the recommended default

All direct-readable codecs compete. Binary codecs only enter the race in
`transport` mode, because base64-compressed bytes are not LLM-readable and
usually cost more tokens.

### Transport — reversible archives

The payload is a self-describing envelope that is decoded before the model
sees it. This saves **storage and bandwidth**, not input tokens. If you
decompress first, the model still reads the original text.

```python
result = compress(document, mode="transport")
open("doc.tr1", "w").write(result.embedded())

# later, before (or instead of) calling the LLM
from tokenreducer import decompress
original = decompress(open("doc.tr1").read())
```

Binary packing (gzip, lzma, zstd, brotli) is available for transport:

```bash
tokenreducer compress data.json --pack zstd -o data.trb
tokenreducer decompress --packed data.trb -o data.json
```

`zstd`/`brotli` require their optional extras.

### No model or API key is required

`compress`, `decompress`, `inspect`, `bench` and `codecs` are fully offline.
The package has no LLM dependency, never imports a client, and never makes a
network call. Token counting uses a local tokenizer.

Only the optional `eval` command contacts a model, because measuring whether a
compressed document is still understandable requires one. It speaks the common
`/chat/completions` JSON shape, so any endpoint works — OpenAI, vLLM, Ollama,
LM Studio, OpenRouter — and local endpoints need no API key.

---

## How it works

```text
input text
   │
   ├─ split into contiguous blocks (JSON, JSONL, tables, logs, prose, ...)
   │
   ├─ for each block:
   │     encode candidates → decode to verify → count tokens → score
   │     keep the cheapest; identity is always a candidate
   │
   ├─ concatenate the winning block payloads
   │
   ├─ document-level check: payload + hint < original?
   │     no  → return the whole document unchanged
   │     yes → keep the compressed payload
   │
   └─ payload + manifest (sidecar, or embedded as a TR1: header)
```

The manifest is a small JSON object:

```json
{"v":1,"m":"hybrid","t":"cl100k_base",
 "b":[["compact_json",{},412],["table_typed",{},88]],
 "ob":[1100,260],"ot":1234,"ct":456}
```

- `b` — `[format, metadata, character length]` per block
- `ob` — original character length per block
- `ot` / `ct` — original and compressed token counts
- `v`, `m`, `t` — manifest version, mode, tokenizer name

The body is the concatenation of the encoded blocks, so no inline block
markers are needed. Decoding slices by length and applies each block’s codec.

---

## Codecs

| Codec | What it does | Reversible | Direct-readable |
|---|---|---|---|
| `identity` | Leave the block unchanged | yes | yes |
| `compact_json` | Remove insignificant JSON whitespace | yes (data) | yes |
| `jsonl` | JSON array → one value per line | yes (data) | yes |
| `jsonl_compact` | Compact each value in a JSON Lines stream | yes (data) | yes |
| `table` | Repeated-key elimination: header + rows | yes (data) | yes |
| `table_typed` | Table with per-column type tags (drops JSON quotes) | yes (data) | yes |
| `jsonl_table` | JSONL objects → header + rows, back to JSONL | yes | yes |
| `jsonl_typed_table` | Typed table for JSONL objects | yes | yes |
| `md_table` | Remove padding from a Markdown table | yes | yes |
| `fenced_json` | Compact JSON inside a Markdown code fence | yes (data) | yes |
| `toml` | JSON → TOML when the shape allows it | yes (data) | yes |
| `yaml` | JSON → YAML (optional PyYAML) | yes (data) | yes |
| `dict` | Repeated strings → `@0`, `@1`, ... with inline legend | yes | yes |
| `abbrev` | Repeated phrases → acronyms with inline legend | yes | yes |
| `log_prefix` | Runs of lines sharing a long prefix | yes | yes |
| `gzip`/`lzma`/`zstd`/`brotli` | Binary transport, base64 in text form | yes | **no** |

“Reversible (data)” means JSON is reconstructed data-for-data: key order and
whitespace may be normalised. Use `strict=True` for byte-exact output.

### Repeated-key elimination

```json
[{"id":1,"name":"A","active":true},
 {"id":2,"name":"B","active":false}]
```

becomes:

```text
id|name|active
1|"A"|true
2|"B"|false
```

Keys appear once. Cell values are compact JSON, so strings, numbers, booleans,
nulls, nested objects and arrays round-trip without type tags. Pipes,
backslashes and newlines inside cells are escaped.

Rows do not need identical keys. The header is the union of all keys, and an
empty cell means “key absent” — distinct from a present `null`:

```text
id|name|email|active
1|"Alice"|"a@example.com"|
2|"Bob"||
3||"c@example.com"|true
```

The typed variant writes a type per column and drops JSON quotes for strings:

```text
id:n|name:s|email:s|active:b
1|Alice|a@example.com|~
2|Bob|~|~
3|~|c@example.com|true
```

`~` means the key is absent, so heterogeneous and optional fields survive.
When every value in a column has the same type the typed form is usually
cheaper; otherwise the JSON-cell form wins on verification.

### JSON Lines

Both compact and pretty-printed JSONL are accepted, including CRLF streams.
The output stays line-oriented rather than being converted to a JSON array:

```text
{"id":1,"name":"Ada"}
{"id":2,"name":"Grace"}
```

`jsonl_compact` removes whitespace; `jsonl_table` / `jsonl_typed_table`
eliminate repeated keys.

### Markdown tables

Padding and separator width are removed while the header and data cells stay
byte-identical:

```text
| component | p50 | p95 |
|-----------|-----|-----|
| search    | 120 | 890 |
```

becomes:

```text
component|p50|p95
---|---|---
search|120|890
```

### Dictionary compression

```text
@0=The University of Hannover
@0 offers research.
@0 provides education.
@0 operates laboratories.
```

The legend is inline, so a direct-mode LLM can resolve it. The reference prefix
is chosen to be absent from the payload, which makes decoding unambiguous.
Terms are selected greedily by token savings, not character count.

### Context-aware abbreviation

```text
@API=application programming interface
The API returns an API response.
```

Acronyms are only accepted when they do not already occur in the payload.

### Prefix extraction (logs)

```text
@P0=2026-11-30T12:00:01Z INFO api.gateway request_id=
req-01 method=GET path=/v1/users status=200
req-02 method=GET path=/v1/users status=200
@P0.
```

---

## Adaptive block compression

A document is split into contiguous blocks, and each block gets its own best
format. The concatenation of the blocks is exactly the input, so no inline
block markers are needed.

```text
DOCUMENT
├── Metadata       → compact JSON / TOML
├── Table          → dictionary or md_table
├── Description    → dictionary / abbreviation
├── Server logs    → prefix extraction
└── Configuration  → TOML
```

The splitter recognises:

- whole-document JSON;
- whole-document JSONL, including pretty-printed and CRLF streams;
- JSON objects/arrays embedded in prose (at a line start);
- fenced code blocks (with JSON compaction inside `json` fences);
- Markdown tables;
- runs of log lines;
- prose paragraphs and blank-line runs.

Per-block codec candidates are restricted by block kind, which keeps the search
small and avoids nonsensical attempts (for example TOML on prose).

Set `adaptive=False` to treat the document as one block. The whole document is
still classified first, so JSON/TOML/table codecs remain available:

```python
result = compress(document, adaptive=False)
```

---

## Cost model and guarantees

For each block the optimizer:

1. generates candidates with the applicable codecs;
2. decodes each candidate and compares it with the original data;
3. discards anything that does not round-trip;
4. counts tokens with the target tokenizer;
5. minimises:

```text
C = T_payload + T_hint + λ · risk · T_payload
```

- `T_payload` — tokens in the compressed block.
- `T_hint` — tokens in the decoder instruction for that format. It is paid
  **once per document**, not once per block: `compress` sums the distinct
  formats’ hints after block selection. Self-describing formats cost 0.
- `risk` — a per-codec interpretation-risk estimate:
  `identity` 0, `compact_json` 0.02, `jsonl` / `jsonl_compact` /
  `fenced_json` 0.04, `yaml` 0.05, `toml` 0.06, `log_prefix` 0.08,
  `table` / `md_table` 0.10, `jsonl_table` 0.12, `table_typed` 0.16,
  `jsonl_typed_table` 0.18, `dict` 0.22, `abbrev` 0.28,
  binary transports 1.0.
- `λ` — risk penalty (`--lambda`, default `0.5`). Set `0` to optimise tokens
  only, or raise it if your model is unreliable with exotic layouts.

### The guarantee

Selection is risk-adjusted, so a fewer-token candidate can lose to `identity`
on purpose. That is different from the actual token count.

The compressor guarantees all of the following for `direct` and `hybrid`:

- `identity` is always a candidate, so no block is expanded;
- after assembly, if `T_payload + T_hint >= T_original`, the whole document is
  returned unchanged;
- therefore `result.total_tokens <= result.original_tokens`;
- `result.decode()` reproduces the original data;
- no model or network call is made.

`transport` mode optimises bytes, not tokens; its token numbers are diagnostic
only.

### Selection cost vs reported savings

| Number | What it charges |
|---|---|
| `savings_pct` | payload only |
| `net_savings_pct` | payload + decoder hint |
| `embedded_savings_pct` | payload + `TR1:` header (hints are separate) |

Report whichever one you actually send. If you omit the hint, the model may not
interpret the payload correctly, so payload-only savings can overestimate the
real API saving.

---

## Understanding the numbers

```python
result = compress(document, tokenizer="cl100k_base")

result.original_tokens   # tokens in the input
result.tokens            # tokens in result.text
result.hint_tokens       # tokens in the instructions you must also send
result.total_tokens      # tokens + hint_tokens
result.embedded_tokens   # TR1: header + payload
result.saved             # original_tokens - tokens
result.net_saved         # original_tokens - total_tokens

result.savings_pct          # 100 * saved / original_tokens
result.net_savings_pct      # 100 * net_saved / original_tokens
result.embedded_savings_pct # 100 * (original - embedded) / original_tokens
```

The hint strings are available so you can actually send them:

```python
result.hints()   # e.g. ["key:type; s=string n=number ...; ~=absent."]
```

If you use a system prompt that explains the formats, you can send that once
instead; `tokenreducer eval` accounts for it automatically.

`result.stats()` returns all of this as a dict:

```python
{
    "mode": "hybrid",
    "tokenizer": "cl100k_base",
    "original_tokens": 3627,
    "tokens": 1365,
    "saved": 2262,
    "savings_pct": 62.37,
    "hint_tokens": 21,
    "hints": ["key:type; s=string n=number b=bool z=null x=JSON; ~=absent."],
    "total_tokens": 1386,
    "net_saved": 2241,
    "net_savings_pct": 61.79,
    "header_tokens": 94,
    "embedded_tokens": 1459,
    "embedded_savings_pct": 59.77,
    "blocks": 1,
    "formats": ["table_typed"],
    "block_details": [{"kind": "json", "format": "table_typed", "tokens": 1365}],
}
```

(The exact values depend on the document and tokenizer.)

---

## Losslessness

- Plain text is reconstructed byte-for-byte.
- JSON is reconstructed **data-for-data**: key order and whitespace may be
  normalised (for example, pretty JSON becomes compact JSON). This is what makes
  JSON compression worthwhile.
- JSONL and Markdown tables are compared semantically: line endings, padding
  and separator width may be normalised.
- Use `strict=True` / `--strict` to require byte-exact reconstruction. In that
  mode only formatting-preserving candidates are eligible.

`Compressed.matches(original)` checks losslessness block-by-block, including
embedded JSON, JSONL, tables and fenced JSON:

```python
result = compress(document)
assert result.matches(document)
```

For a whole JSON document, `result.decode()` returns compact canonical JSON.
For a mixed document, JSON blocks are compacted in place.

---

## CLI reference

```bash
tokenreducer --help
tokenreducer <command> --help
```

| Command | Purpose |
|---|---|
| `compress` | compress a file or stdin |
| `decompress` | restore the original document |
| `inspect` | score every codec on one document |
| `bench` | run the built-in sample suite |
| `codecs` | list codecs, risk and availability |
| `eval` | optional accuracy harness (needs a model endpoint) |

### Common flags

Availability varies by command; use `tokenreducer <command> --help` for the
exact set.

| Flag | Meaning |
|---|---|
| `--tokenizer auto\|heuristic\|chars\|cl100k_base\|o200k_base\|hf:<model>` | tokenizer used for scoring |
| `--mode direct\|hybrid\|transport` | optimisation target |
| `--lambda FLOAT` | risk penalty (default `0.5`) |
| `--min-savings INT` | minimum gain before dictionary/abbrev/log codecs accept a term (default `8`) |
| `--max-terms INT` | cap on dictionary/abbreviation terms (default `64`) |
| `--exclude a,b` | disable specific codecs |
| `--strict` | require byte-exact reconstruction |
| `--no-adaptive` | treat the document as one block |
| `--json` | machine-readable output |

### Examples

```bash
# token counts and chosen formats for the built-in samples
tokenreducer bench --tokenizer cl100k_base

# show every codec's token count for one document
tokenreducer inspect data.json --tokenizer cl100k_base

# compress to stdout (stats go to stderr)
tokenreducer compress data.json --tokenizer cl100k_base > data.min

# self-contained payload (header + body)
tokenreducer compress data.json --embed -o data.tr1
tokenreducer decompress data.tr1 -o restored.json

# sidecar manifest: smallest direct payload, no header overhead
tokenreducer compress data.json --manifest data.manifest.json -o data.min
tokenreducer decompress data.min --manifest data.manifest.json -o restored.json

# machine-readable output
tokenreducer compress data.json --json
tokenreducer inspect data.json --json
tokenreducer bench --json

# show per-block decisions
tokenreducer compress mixed.md --explain -q > /dev/null

# disable specific codecs (e.g. force the dictionary representation)
tokenreducer compress notes.txt --exclude abbrev,log_prefix

# binary transport container
tokenreducer compress data.json --pack zstd -o data.trb
tokenreducer decompress --packed data.trb -o data.json

# list what is available in this environment
tokenreducer codecs
```

`decompress` accepts a payload with a `TR1:` header, a payload plus
`--manifest`, or a packed `TRB1:` container with `--packed`.

`compress` prints stats to stderr unless `-q/--quiet` is used. Exit code `0`
means success; `2` means a handled error (bad input, missing manifest, missing
optional dependency).

---

## Python API

```python
from tokenreducer import compress, decompress, inspect_candidates, get_tokenizer

tokenizer = get_tokenizer("cl100k_base")   # or "heuristic", "chars", "hf:..."

result = compress(
    document,
    tokenizer=tokenizer,
    mode="hybrid",      # direct | hybrid | transport
    adaptive=True,
    lambda_=0.5,
    strict=False,
    min_savings=8,
    max_terms=64,
    exclude=None,       # e.g. {"abbrev", "log_prefix"}
)
```

### `compress()` arguments

| Argument | Default | Meaning |
|---|---|---|
| `tokenizer` | `"auto"` | tokenizer name or `Tokenizer` object |
| `mode` | `"hybrid"` | `direct`, `hybrid` or `transport` |
| `adaptive` | `True` | split into blocks and optimise each |
| `lambda_` | `0.5` | interpretation-risk penalty |
| `strict` | `False` | require byte-exact reconstruction |
| `min_savings` | `8` | minimum token gain for term-based codecs |
| `max_terms` | `64` | term cap for dictionary/abbreviation |
| `exclude` | `None` | codec names to disable |

### `Compressed` fields and methods

```python
result.text             # payload to send to the LLM
result.manifest         # sidecar needed for decoding
result.mode
result.tokenizer
result.tokens           # token count of the payload
result.original_tokens
result.savings_pct      # payload-only reduction
result.hint_tokens      # decoder instruction cost (once per document)
result.hints()          # the actual distinct instruction strings to send
result.total_tokens     # tokens + hint_tokens
result.net_savings_pct  # reduction after the hint
result.embedded_tokens  # TR1: header + payload, if you embed
result.formats()        # ['table_typed'] or ['text', 'toml', ...]
result.decode()         # reconstruct (JSON formatting normalised)
result.matches(text)    # lossless check
result.embedded()       # TR1: header + payload
result.stats()          # dict for logging / dashboards
```

Decoding:

```python
decompress(result.text, result.manifest)   # sidecar
decompress(result.embedded())              # self-contained
```

### `inspect_candidates()`

```python
for row in inspect_candidates(document, tokenizer="cl100k_base"):
    print(
        row["format"],
        row["tokens"],
        row["hint_tokens"],
        row["score"],
        row["net_score"],
        row["lossless"],
    )
```

Rows are sorted by the same risk-adjusted score the optimizer uses. The first
lossless row is normally what `compress(adaptive=False)` picks; `net_score`
adds the hint so you can see whether a format is only winning before it is
explained.

Each row contains:

| Key | Meaning |
|---|---|
| `format` | codec name |
| `tokens` | payload tokens, or `None` |
| `bytes` | UTF-8 payload bytes, or `None` |
| `risk` | codec risk estimate |
| `hint_tokens` | instruction cost |
| `score` | risk-adjusted selection cost |
| `net_score` | `score + hint_tokens` |
| `lossless` | whether it round-tripped |
| `reason` | why it was rejected |
| `preview` | first 160 characters of the payload |

---

## Evaluating comprehension

Token reduction is worthless if the model answers worse. The evaluation harness
compresses each document in direct mode, asks the same questions against the
original and the compressed text, and reports both.

Dataset (JSONL, one document per line):

```json
{"document": "...", "questions": [
  {"q": "Which city?", "answers": ["Hannover"]}
]}
```

Local endpoint, no key:

```bash
tokenreducer eval \
  --dataset eval.jsonl \
  --model llama3 \
  --base-url http://localhost:11434/v1 \
  --tokenizer heuristic \
  --mode direct
```

Hosted endpoint, optional key:

```bash
export OPENAI_API_KEY=...        # or pass --api-key
tokenreducer eval \
  --dataset eval.jsonl \
  --model gpt-4o-mini \
  --base-url https://api.openai.com/v1 \
  --tokenizer o200k_base \
  --mode direct
```

Output includes token totals, payload and net savings, accuracy for original vs
compressed, and per-question misses. The client is provider-neutral: use
`--base-url`, `TOKENREDUCER_BASE_URL` or `OPENAI_BASE_URL` for any
chat-completions server.

The eval harness charges the system prompt and per-question boilerplate in its
net savings, and charges the decoder hint when no system prompt is supplied.
This is the most honest end-to-end number the project reports.

---

## Install

Core install (no dependencies):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional extras:

```bash
pip install -e '.[tiktoken]'     # exact OpenAI token counts
pip install -e '.[yaml]'         # YAML candidates
pip install -e '.[zstd,brotli]'  # transport codecs
pip install -e '.[hf]'           # HuggingFace tokenizers
pip install -e '.[all]'          # everything above except hf
```

Python 3.11+ is required (the TOML codec uses `tomllib`). The core is pure
Python and works without any optional package; missing extras simply disable
the corresponding codec.

---

## Project layout

```text
tokenreducer/
  optimizer.py     candidate generation, scoring, compress/decompress
  adaptive.py      document splitting into contiguous blocks
  envelope.py      manifest encoding, TR1 header, TRB1 binary container
  verify.py        round-trip and semantic-equality checks
  jsonutil.py      shared JSON/JSONL/Markdown parsing and equality
  tokenizers.py    tiktoken / HuggingFace / heuristic counters
  evaluate.py      accuracy harness
  llm.py           optional chat-completions client for eval only
  codecs/
    json_codec.py  compact JSON, JSONL, typed tables, Markdown tables
    toml_codec.py  JSON -> TOML with representability checks
    yaml_codec.py  optional YAML
    dictionary.py  repeated strings -> @0 legend
    abbrev.py      repeated phrases -> acronym legend
    logs.py        shared-prefix extraction
    transport.py   gzip / lzma / zstd / brotli
tests/             59 unit, fuzz, CLI and offline tests
```

---

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[all]'
python -m unittest discover -s tests -v
python -m tokenreducer bench --tokenizer heuristic
```

The test suite includes:

- round-trip tests for every codec and sample;
- strict byte-exact tests;
- adaptive-splitting tests;
- CLI end-to-end tests;
- randomized fuzz tests for tables, JSONL and Markdown;
- an offline test proving the core never imports the LLM client.

---

## Limitations

- JSON is lossless at the data level, not byte level (unless `strict=True`).
- Dictionary/abbreviation legends and typed-table headers have overhead, so
  small documents often gain nothing; `identity` correctly wins there.
- `risk` values are heuristics. Use the evaluation harness for your model and
  your data instead of trusting them blindly.
- The hint is a short instruction, not a full decoder. A model still has to
  follow it; evaluate on your own data before relying on a risky format.
- Binary transports do not reduce LLM input tokens.
- Token counts depend on the tokenizer version. The heuristic tokenizer is a
  fast approximation, not an exact BPE count.
- No streaming, and no arithmetic/LLMZip-style coding yet.

---

## FAQ

**Does it need an LLM or an API key?**
No. Compression is offline. Only `tokenreducer eval` needs a model, and that is
optional.

**Does it work with local models?**
Yes. `eval` accepts any `/chat/completions` endpoint via `--base-url`, including
keyless local servers.

**Does compression lose information?**
No. Only candidates that round-trip are accepted; it never summarises or drops
content. JSON may be reformatted (whitespace/key order) unless `strict=True`,
but the data is unchanged.

**Is it deterministic?**
Yes. The same input, tokenizer and options produce the same payload and
manifest.

**Why did `identity` win?**
The candidate was larger after the risk penalty, or its decoder hint made the
net saving negative. Small documents often gain nothing, and the compressor
returns them unchanged.

**Can I send `result.text` straight to the model?**
In `direct`/`hybrid`, yes — but also send `result.hints()` (or an equivalent
system prompt) so the model can interpret the format.

**How do I decode later?**
Keep `result.manifest` as a sidecar, or use `result.embedded()` to put the
manifest in a `TR1:` header.

**Does it send my data anywhere?**
The core never does. `eval` sends documents and prompts only to the endpoint
you configure.

**Can I use it for storage instead of LLM input?**
Yes, use `mode="transport"` or `--pack`, which optimise bytes rather than
tokens.

**Why not just gzip?**
gzip optimises bytes and produces text the model cannot read. `tokenreducer`
optimises tokens and keeps the payload interpretable.

---

## Roadmap

- Optional arithmetic coding for transport.
- Batch/streaming APIs and a small HTTP service.
- RAG integration: compress retrieved chunks per source type.
- More tokenizer presets and per-model risk calibration.

## Inspiration

- *Language Modeling Is Compression* — https://arxiv.org/html/2306.04050v2
- `text-compressor` — https://github.com/zirui-ray-liu/text-compressor

## License

MIT.
