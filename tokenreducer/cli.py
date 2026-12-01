"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .codecs import all_codecs
from .envelope import pack, unpack, unwrap
from .optimizer import MODES, compress, decompress, inspect_candidates
from .samples import SAMPLES


def _read_text(path: str | None) -> str:
    if path in (None, "-"):
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _read_bytes(path: str | None) -> bytes:
    if path in (None, "-"):
        return sys.stdin.buffer.read()
    with open(path, "rb") as handle:
        return handle.read()


def _write_text(path: str | None, text: str, *, add_newline: bool = False) -> None:
    if path in (None, "-"):
        sys.stdout.write(text)
        if add_newline and text and not text.endswith("\n"):
            sys.stdout.write("\n")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _write_bytes(path: str | None, data: bytes) -> None:
    if path in (None, "-"):
        sys.stdout.buffer.write(data)
        return
    with open(path, "wb") as handle:
        handle.write(data)


def _exclude(args: argparse.Namespace) -> set[str]:
    raw = getattr(args, "exclude", "") or ""
    return {item.strip() for item in raw.split(",") if item.strip()}


def _print_stats(
    result,
    *,
    packed_bytes: int | None = None,
    original_bytes: int | None = None,
    embedded: bool = False,
) -> None:
    if packed_bytes is not None:
        print(
            f"{original_bytes} -> {packed_bytes} bytes packed "
            f"({100 * (original_bytes - packed_bytes) / original_bytes:.1f}% saved)"
            if original_bytes
            else f"{packed_bytes} bytes packed",
            file=sys.stderr,
        )
        return

    parts = [
        f"{result.original_tokens} -> {result.tokens} tokens "
        f"({result.savings_pct:.1f}% payload)"
    ]
    if result.hint_tokens:
        parts.append(
            f"net {result.total_tokens} ({result.net_savings_pct:.1f}% after hint)"
        )
    if embedded:
        parts.append(
            f"embedded {result.embedded_tokens} "
            f"({result.embedded_savings_pct:.1f}% with header)"
        )
    parts.append(
        f"{len(result.blocks)} block(s): {', '.join(result.formats()) or 'none'}"
    )
    print(" | ".join(parts), file=sys.stderr)


def _cmd_compress(args: argparse.Namespace) -> int:
    text = _read_text(args.file)
    result = compress(
        text,
        tokenizer=args.tokenizer,
        mode=args.mode,
        adaptive=not args.no_adaptive,
        lambda_=args.lambda_,
        strict=args.strict,
        min_savings=args.min_savings,
        max_terms=args.max_terms,
        exclude=_exclude(args),
    )

    packed = None
    if args.pack:
        packed = pack(result.text, result.manifest, args.pack)
        _write_bytes(args.out, packed)
    elif args.json:
        payload = {
            "text": result.text,
            "manifest": result.manifest,
            "stats": result.stats(),
        }
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        _write_text(
            args.out,
            result.embedded() if args.embed else result.text,
            add_newline=args.out in (None, "-"),
        )

    if args.manifest:
        with open(args.manifest, "w", encoding="utf-8") as handle:
            json.dump(
                result.manifest,
                handle,
                ensure_ascii=False,
                separators=(",", ":"),
            )
    if args.explain:
        for index, block in enumerate(result.blocks):
            preview = block.encoding.text[:70].replace("\n", "\\n")
            print(
                f"[{index}] {block.kind:<6} -> {block.encoding.format:<12} "
                f"{block.tokens:>6} tokens | {preview}",
                file=sys.stderr,
            )
    if not args.quiet:
        _print_stats(
            result,
            packed_bytes=len(packed) if packed is not None else None,
            original_bytes=len(text.encode("utf-8")),
            embedded=args.embed,
        )
        if args.embed and result.embedded_tokens >= result.original_tokens:
            print(
                "warning: the embedded header costs more than the payload "
                "saves; use --manifest for a sidecar",
                file=sys.stderr,
            )
    return 0


def _cmd_decompress(args: argparse.Namespace) -> int:
    if args.packed:
        payload, manifest = unpack(_read_bytes(args.file))
    else:
        payload = _read_text(args.file)
        if args.manifest:
            with open(args.manifest, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        else:
            payload, manifest = unwrap(payload)
    _write_text(args.out, decompress(payload, manifest))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    text = _read_text(args.file)
    rows = inspect_candidates(
        text,
        tokenizer=args.tokenizer,
        mode=args.mode,
        strict=args.strict,
        lambda_=args.lambda_,
        min_savings=args.min_savings,
        max_terms=args.max_terms,
        exclude=_exclude(args),
    )
    if args.json:
        sys.stdout.write(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        return 0

    print(
        f"{'format':<20}{'tokens':>8}{'hint':>6}{'score':>9}{'bytes':>9}"
        f"{'risk':>7}  {'lossless':<9}preview"
    )
    print("-" * 100)
    for row in rows:
        tokens = "-" if row["tokens"] is None else str(row["tokens"])
        hint = "-" if not row["lossless"] else str(row.get("hint_tokens", 0))
        score = (
            "-"
            if row.get("score") is None
            else f"{row['score']:.1f}"
        )
        size = "-" if row.get("bytes") is None else str(row["bytes"])
        lossless = "yes" if row["lossless"] else "no"
        preview = (row.get("preview") or row.get("reason") or "").replace("\n", "\\n")
        print(
            f"{row['format']:<20}{tokens:>8}{hint:>6}{score:>9}{size:>9}"
            f"{row['risk']:>7.2f}  {lossless:<9}{preview[:32]}"
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    rows = []
    for name, text in SAMPLES.items():
        result = compress(
            text,
            tokenizer=args.tokenizer,
            mode=args.mode,
            adaptive=not args.no_adaptive,
            lambda_=args.lambda_,
            exclude=_exclude(args),
        )
        rows.append((name, result))
    if args.json:
        sys.stdout.write(
            json.dumps(
                [{"sample": name, **result.stats()} for name, result in rows],
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        return 0

    print(
        f"{'sample':<18}{'original':>10}{'payload':>10}{'payload%':>10}"
        f"{'net%':>8}  formats"
    )
    print("-" * 96)
    total_original = total_payload = total_net = 0
    for name, result in rows:
        total_original += result.original_tokens
        total_payload += result.tokens
        total_net += result.total_tokens
        print(
            f"{name:<18}{result.original_tokens:>10}{result.tokens:>10}"
            f"{result.savings_pct:>9.1f}%{result.net_savings_pct:>7.1f}%  "
            f"{', '.join(result.formats())}"
        )
    payload_pct = (
        100 * (total_original - total_payload) / total_original
        if total_original
        else 0.0
    )
    net_pct = (
        100 * (total_original - total_net) / total_original
        if total_original
        else 0.0
    )
    print("-" * 96)
    print(
        f"{'total':<18}{total_original:>10}{total_payload:>10}"
        f"{payload_pct:>9.1f}%{net_pct:>7.1f}%"
    )
    return 0


def _cmd_codecs(args: argparse.Namespace) -> int:
    for codec in all_codecs():
        print(
            f"{codec.name:<14} direct={str(codec.direct):<5} "
            f"risk={codec.risk:<5} available={codec.available()}"
        )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import evaluate, load_dataset
    from .llm import ChatCompletionsClient

    documents = load_dataset(args.dataset)
    client = ChatCompletionsClient(
        args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
    )
    report = evaluate(
        documents,
        client,
        tokenizer=args.tokenizer,
        mode=args.mode,
        limit=args.limit,
    )
    if args.json:
        sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return 0

    print(
        f"documents={report['documents']} questions={report['questions']} "
        f"tokens={report['original_tokens']}->{report['compressed_tokens']} "
        f"({report['savings_pct']}% payload, {report['net_savings_pct']}% net)"
    )
    print(
        f"instructions: system={report['system_tokens']} tokens, "
        f"prompt={report['prompt_overhead_tokens']} tokens"
    )
    print(
        f"accuracy: original={report['accuracy_original']}% "
        f"compressed={report['accuracy_compressed']}%"
    )
    for row in report["rows"]:
        print(
            f"  doc {row['document']}: {row['original_tokens']}->"
            f"{row['compressed_tokens']} tokens, {row['savings_pct']}% payload, "
            f"{row['hint_tokens']} hint tokens, "
            f"{', '.join(row['formats'])}"
        )
        for item in row["questions"]:
            mark = "ok" if item["compressed_ok"] else "MISS"
            print(f"    [{mark}] {item['q']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokenreducer",
        description="Lossless, tokenizer-aware text compression for LLM inputs.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--tokenizer",
            default="auto",
            help="auto | heuristic | chars | cl100k_base | o200k_base | hf:<model>",
        )
        p.add_argument(
            "--mode",
            choices=MODES,
            default="hybrid",
            help="direct = LLM-readable, transport = smallest bytes, "
            "hybrid = token-optimal (default)",
        )
        p.add_argument(
            "--lambda",
            dest="lambda_",
            type=float,
            default=0.5,
            help="interpretation-risk penalty (0 = tokens only)",
        )

    p = sub.add_parser("compress", help="compress a file or stdin")
    p.add_argument("file", nargs="?", default="-")
    p.add_argument("-o", "--out")
    p.add_argument("--no-adaptive", action="store_true")
    p.add_argument("--strict", action="store_true", help="require byte-exact round-trip")
    p.add_argument("--min-savings", type=int, default=8)
    p.add_argument("--max-terms", type=int, default=64)
    p.add_argument(
        "--exclude", default="", help="comma-separated codecs to disable"
    )
    p.add_argument("--embed", action="store_true", help="prefix a self-contained TR1 header")
    p.add_argument("--manifest", help="write the JSON manifest here")
    p.add_argument("--pack", choices=["gzip", "lzma", "zstd", "brotli"])
    p.add_argument("--json", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--explain", action="store_true", help="show per-block decisions")
    add_common(p)
    p.set_defaults(func=_cmd_compress)

    p = sub.add_parser("decompress", help="restore the original document")
    p.add_argument("file", nargs="?", default="-")
    p.add_argument("-o", "--out")
    p.add_argument("--manifest", help="JSON manifest (if the payload has no TR1 header)")
    p.add_argument("--packed", action="store_true", help="read a TRB1 binary container")
    p.set_defaults(func=_cmd_decompress)

    p = sub.add_parser("inspect", help="score every codec on the whole document")
    p.add_argument("file", nargs="?", default="-")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--min-savings", type=int, default=8)
    p.add_argument("--max-terms", type=int, default=64)
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--exclude", default="", help="comma-separated codecs to disable"
    )
    add_common(p)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("bench", help="run the built-in sample suite")
    p.add_argument("--no-adaptive", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--exclude", default="", help="comma-separated codecs to disable"
    )
    add_common(p)
    p.set_defaults(func=_cmd_bench)

    p = sub.add_parser("codecs", help="list codecs and availability")
    p.set_defaults(func=_cmd_codecs)

    p = sub.add_parser(
        "eval",
        help="measure answer accuracy on compressed input (optional, needs a model)",
    )
    p.add_argument("--dataset", required=True, help="JSONL dataset")
    p.add_argument("--model", required=True, help="model name understood by the endpoint")
    p.add_argument(
        "--base-url",
        help="chat-completions endpoint (e.g. http://localhost:11434/v1)",
    )
    p.add_argument("--api-key", help="optional; local endpoints often need none")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--limit", type=int)
    p.add_argument("--json", action="store_true")
    add_common(p)
    p.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BrokenPipeError:  # pragma: no cover - shell plumbing
        return 0
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
