# tokenreducer

**Lossless, tokenizer-aware compression for LLM inputs.**

`tokenreducer` does not hard-code "JSON becomes TOML" or "text becomes a
dictionary". It generates several candidate representations, rejects any that
do not round-trip, counts the survivors with the tokenizer that will actually
consume the payload, and keeps the cheapest one.

That matters because the best format depends on the data and the model:

* a 60-row JSON array is cheapest as a **table** with one header row,
* a nested config can be cheaper as **TOML** or as **compact JSON**, depending
  on the tokenizer and the key names,
* a log file is cheapest as a **prefix-extracted** block,
* prose with repeated phrases is cheapest as a **dictionary** or **abbreviation**,
* sometimes plain text is already optimal.

```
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

`payload%` ignores the decoder hint; `net%` charges each distinct format's
hint once per document. With `cl100k_base` the same samples go
`7222 -> 3889` (46.2% payload, 45.1% net).

(Token counts above use the dependency-free heuristic tokenizer. Install
`tiktoken` and pass `--tokenizer cl100k_base` for exact OpenAI counts.)

Why measure instead of assuming? For `config.json`:

```
cl100k_base:  compact_json 133 tokens   toml 161 tokens
heuristic:    compact_json 234 tokens   toml 194 tokens
```

The winner flips. `tokenreducer` measures both and picks per document, per
block, and per tokenizer.

---

## The two modes that matter

The project deliberately separates two goals that are often confused.

### Mode A — Direct LLM consumption

The compressed text is what the model reads. No decoder runs between the
compressor and the model. This is the mode that **reduces input tokens** and
therefore API cost.

```python
from tokenreducer import compress

result = compress(document, tokenizer="cl100k_base", mode="direct")
llm_input = result.text          # send this
print(result.net_savings_pct)    # payload saving after the decoder hint
```

Formats must remain interpretable: tables, TOML, compact JSON, dictionaries
with an inline legend, abbreviations with an inline legend.

### Mode B — Reversible transport

The payload is a self-describing envelope that is decoded before the model sees
it. This saves **storage and bandwidth**, not input tokens. If you decompress
first, the model still reads the full original text.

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

`zstd`/`brotli` require their optional extras. They are never selected in
direct/hybrid mode because base64-compressed bytes are not LLM-readable and
usually cost *more* tokens.

### Mode C — Hybrid (default)

All candidates compete. Direct-readable codecs are the primary target; binary
codecs only enter the race in `transport` mode. This is the recommended
setting.

### No model or API key is required

`compress`, `decompress`, `inspect`, `bench` and `codecs` are fully offline.
The package has no LLM dependency, never imports a client, and never makes a
network call. Token counting uses a local tokenizer.

Only the optional `eval` command contacts a model, because measuring whether a
compressed document is still understandable requires one. It speaks the common
`/chat/completions` JSON shape, so any endpoint works — OpenAI, vLLM, Ollama,
LM Studio, OpenRouter — and local endpoints need no API key.

---

## Techniques implemented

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

### Repeated-key elimination

```json
[{"id":1,"name":"A","active":true},
 {"id":2,"name":"B","active":false}]
```

becomes:

```
id|name|active
1|"A"|true
2|"B"|false
```

Keys appear once. Cell values are compact JSON, so strings, numbers, booleans,
nulls, nested objects and arrays round-trip without type tags. Pipes,
backslashes and newlines inside cells are escaped.

Rows do not need identical keys. The header is the union of all keys, and an
empty cell means "key absent" — distinct from a present `null`:

```
id|name|email|active
1|"Alice"|"a@example.com"|
2|"Bob"||
3||"c@example.com"|true
```

The typed variant writes a type per column and drops JSON quotes for strings:

```
id:n|name:s|email:s|active:b
1|Alice|a@example.com|~
2|Bob|~|~
3|~|c@example.com|true
```

`~` means the key is absent, so heterogeneous and optional fields survive.
When every value in a column has the same type the typed form is usually
cheaper; otherwise the JSON-cell form wins on verification.

### Markdown tables

Padding and separator width are removed while the header and data cells stay
byte-identical:

```
| component | p50 | p95 |
|-----------|-----|-----|
| search    | 120 | 890 |
```

becomes:

```
component|p50|p95
---|---|---
search|120|890
```

### Dictionary compression

```
@0=The University of Hannover
@0 offers research.
@0 provides education.
@0 operates laboratories.
```

The legend is inline, so a direct-mode LLM can resolve it. The reference prefix
is chosen to be absent from the payload, which makes decoding unambiguous.
Terms are selected greedily by token savings, not character count.

### Context-aware abbreviation

```
@API=application programming interface
The API returns an API response.
```

Acronyms are only accepted when they do not already occur in the payload.

### Prefix extraction (logs)

```
@P0=2026-11-30T12:00:01Z INFO api.gateway request_id=
req-01 method=GET path=/v1/users status=200
req-02 method=GET path=/v1/users status=200
@P0.
```

---

## Adaptive block compression

A document is split into contiguous blocks, and each block gets its own best
format. The concatenation of the blocks is exactly the input, so no inline
block markers are needed — the manifest records the encoded lengths.

```
DOCUMENT
├── Metadata       → compact JSON / TOML
├── Table          → dictionary (already tabular)
├── Description    → dictionary / abbreviation
├── Server logs    → prefix extraction
└── Configuration  → TOML
```

The splitter recognises:

* whole-document JSON,
* whole-document JSONL, including pretty-printed and CRLF streams,
* JSON objects/arrays embedded in prose,
* fenced code blocks (with JSON compaction inside `json` fences),
* Markdown tables,
* runs of log lines,
* prose paragraphs and blank-line runs.

Per-block codec candidates are restricted by block kind, which keeps the search
small and avoids nonsensical attempts (e.g. TOML on prose).

---

## The optimizer and its cost function

For each block:

1. Generate candidates with the applicable codecs.
2. Decode each candidate and compare it with the original data. Anything that
   does not round-trip is discarded.
3. Count tokens with the target tokenizer.
4. Minimise:

```
C = T_payload + T_hint + λ · risk · T_payload
```

* `T_payload` — tokens in the compressed block.
* `T_hint` — tokens in the decoder instruction for that format. It is paid
  **once per document**, not once per block: `compress` sums the distinct
  formats' hints after block selection. Self-describing formats cost 0.
* `risk` — a per-codec interpretation-risk estimate: `identity` 0,
  `compact_json` 0.02, `jsonl` 0.04, `fenced_json` 0.04, `yaml` 0.05,
  `toml` 0.06, `log_prefix` 0.08, `table` 0.10, `md_table` 0.10,
  `jsonl_table` 0.12, `table_typed` 0.16, `jsonl_typed_table` 0.18,
  `dict` 0.22, `abbrev` 0.28, binary transports 1.0.
* `λ` — risk penalty (`--lambda`, default `0.5`). Set `0` to optimise tokens
  only, or raise it if your model is unreliable with exotic layouts.

Because `identity` is always a candidate, no block is expanded. After assembly
there is a second, document-level check: if the concatenated payload plus its
hints is not smaller than the original document, `compress` returns the whole
document as identity. Tokenizers merge across block boundaries, so this is the
only way to guarantee a non-negative net saving.

`Compressed.savings_pct` is payload-only. `net_savings_pct` charges the hints;
`embedded_savings_pct` charges the `TR1:` header too. Report whichever one you
actually send.

---

## Losslessness semantics

* Plain text is reconstructed byte-for-byte.
* JSON is reconstructed **data-for-data**: key order and whitespace may be
  normalised (for example, pretty JSON becomes compact JSON). This is what makes
  JSON compression worthwhile.
* Use `strict=True` / `--strict` to require byte-exact reconstruction. In that
  mode only formatting-preserving candidates are eligible.

`Compressed.matches(original)` checks losslessness block-by-block, including
embedded JSON:

```python
result = compress(document)
assert result.matches(document)
```

For a whole JSON document, `result.decode()` returns compact canonical JSON.
For a mixed document, JSON blocks are compacted in place.

---

## Install

```bash
pip install -e .                 # core, no dependencies
pip install -e '.[tiktoken]'     # exact OpenAI token counts
pip install -e '.[yaml]'         # YAML candidates
pip install -e '.[zstd,brotli]'  # transport codecs
pip install -e '.[all]'
```

Python 3.11+ (uses `tomllib`).

---

## CLI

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

# show per-block decisions
tokenreducer compress mixed.md --explain -q > /dev/null

# disable specific codecs (e.g. force the dictionary representation)
tokenreducer compress notes.txt --exclude abbrev,log_prefix
```

`decompress` accepts a payload with a `TR1:` header, a payload plus
`--manifest`, or a packed `TRB1:` container with `--packed`.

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
)

result.text            # payload to send to the LLM
result.manifest        # sidecar needed for decoding
result.tokens          # token count of the payload
result.original_tokens
result.savings_pct     # payload-only reduction
result.hint_tokens     # decoder instruction cost (once per document)
result.hints()         # the actual distinct instruction strings to send
result.total_tokens    # tokens + hint_tokens
result.net_savings_pct # reduction after the hint
result.embedded_tokens # TR1: header + payload, if you embed
result.formats()       # ['table_typed'] or ['text', 'toml', ...]
result.decode()        # reconstruct (JSON formatting normalised)
result.matches(text)   # lossless check
result.embedded()      # TR1: header + payload
result.stats()         # dict for logging / dashboards

decompress(result.text, result.manifest)
decompress(result.embedded())
```

Inspect before committing:

```python
for row in inspect_candidates(document, tokenizer="cl100k_base"):
    print(
        row["format"], row["tokens"], row["hint_tokens"],
        row["score"], row["net_score"], row["lossless"],
    )
```

Rows are sorted by the same risk-adjusted score the optimizer uses. The first
lossless row is normally what `compress(adaptive=False)` picks; `net_score`
adds the hint so you can see whether a format is only winning before it is
explained.

---

## Measuring quality, not just tokens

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

---

## Project layout

```
tokenreducer/
  optimizer.py     candidate generation, scoring, compress/decompress
  adaptive.py      document splitting into contiguous blocks
  envelope.py      manifest encoding, TR1 header, TRB1 binary container
  verify.py        round-trip and semantic-equality checks
  tokenizers.py    tiktoken / HuggingFace / heuristic counters
  evaluate.py      accuracy harness
  llm.py           optional chat-completions client for eval only
  jsonutil.py      shared JSON/JSONL/Markdown parsing and equality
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

Run the tests:

```bash
python -m unittest discover -s tests -v
```

---

## Known limitations

* JSON is lossless at the data level, not byte level (unless `strict=True`).
* Dictionary/abbreviation legends and typed-table headers have overhead, so
  small documents often gain nothing; `identity` correctly wins there.
* `risk` values are heuristics. Use the evaluation harness for your model and
  your data instead of trusting them blindly.
* The hint is a short instruction, not a full decoder. A model still has to
  follow it; evaluate on your own data before relying on a risky format.
* Binary transports do not reduce LLM input tokens.
* No streaming, and no arithmetic/LLMZip-style coding yet.

## Roadmap

* Optional arithmetic coding for transport.
* Batch/streaming APIs and a small HTTP service.
* RAG integration: compress retrieved chunks per source type.

## Inspiration

* *Language Modeling Is Compression* — https://arxiv.org/html/2306.04050v2
* `text-compressor` — https://github.com/zirui-ray-liu/text-compressor

## License

MIT.
