"""Train the HF byte-level BPE tokenizer on a FineWeb-Edu sample.

Default: stream 300 MB of text from HuggingFaceFW/fineweb-edu, config
sample-10BT, train a BPE tokenizer whose total vocab is 8192 INCLUDING one EOS
token ``<|endoftext|>`` at id 8191, save tokenizer.json and print its sha256.

Examples:
    python scripts/train_tokenizer.py --out artifacts/tokenizer.json
    python scripts/train_tokenizer.py --sample-mb 5 --vocab-size 1024 --out /tmp/toy.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.hf_tokenizer import (
    DEFAULT_VOCAB_SIZE,
    EOS_TOKEN,
    save_tokenizer_json,
    train_byte_level_bpe,
)

DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_DATASET_CONFIG = "sample-10BT"


def iter_texts(
    *,
    dataset: str = DEFAULT_DATASET,
    dataset_config: str = DEFAULT_DATASET_CONFIG,
    split: str = "train",
    sample_bytes: int = 300_000_000,
    max_docs: int | None = None,
    text_file: str | None = None,
    stats: dict | None = None,
    text_field: str = "text",
):
    """Yield texts from a local file or the streaming dataset until budget."""
    stats = stats if stats is not None else {}
    stats.update(docs=0, chars=0, bytes=0)
    if text_file is not None:
        with open(text_file, "r", encoding="utf-8") as handle:
            text = handle.read()
        raw = text.encode("utf-8")
        if sample_bytes is not None and len(raw) > sample_bytes:
            text = raw[:sample_bytes].decode("utf-8", errors="ignore")
            raw = text.encode("utf-8")
        stats.update(docs=1, chars=len(text), bytes=len(raw))
        yield text
        return

    from datasets import load_dataset  # lazy: tests do not need datasets

    stream = load_dataset(
        dataset, name=dataset_config, split=split, streaming=True
    )
    for record in stream:
        text = record.get(text_field)
        if not isinstance(text, str):
            continue
        if sample_bytes is not None and stats["bytes"] >= sample_bytes:
            break
        if max_docs is not None and stats["docs"] >= max_docs:
            break
        stats["docs"] += 1
        stats["chars"] += len(text)
        stats["bytes"] += len(text.encode("utf-8"))
        yield text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument(
        "--dataset-config", "--config", dest="dataset_config",
        default=DEFAULT_DATASET_CONFIG,
    )
    parser.add_argument(
        "--text-field",
        default="text",
        help="record field containing document text (default: text)",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--sample-mb",
        "--sample-size-mb",
        dest="sample_mb",
        type=float,
        default=300.0,
        help="megabytes of UTF-8 text to stream (1e6 bytes per MB)",
    )
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument(
        "--text-file",
        default=None,
        help="local text file instead of streaming (for smoke tests)",
    )
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--eos-token", default=EOS_TOKEN)
    parser.add_argument(
        "--info-out",
        default=None,
        help="optional path to write tokenizer metadata incl. sha256 tokenizer hash",
    )
    parser.add_argument(
        "--out",
        default="artifacts/tokenizer.json",
        help="output tokenizer.json path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.vocab_size < 258:
        raise SystemExit("--vocab-size must be >= 258")
    sample_bytes = None if args.sample_mb is None else int(args.sample_mb * 1_000_000)
    stats: dict = {}
    texts = iter_texts(
        dataset=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        sample_bytes=sample_bytes,
        max_docs=args.max_docs,
        text_file=args.text_file,
        stats=stats,
        text_field=args.text_field,
    )
    started = time.perf_counter()
    tokenizer = train_byte_level_bpe(
        texts,
        vocab_size=args.vocab_size,
        eos_token=args.eos_token,
        min_frequency=args.min_frequency,
    )
    elapsed = time.perf_counter() - started
    digest = save_tokenizer_json(tokenizer, args.out)
    info = {
        "path": args.out,
        "sha256": digest,
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "text_field": args.text_field,
        "sample_mb": args.sample_mb,
        "vocab_size": args.vocab_size,
        "eos_token": args.eos_token,
        "eos_token_id": args.vocab_size - 1,
        "docs": int(stats.get("docs", 0)),
        "chars": int(stats.get("chars", 0)),
        "bytes": int(stats.get("bytes", 0)),
        "elapsed_s": round(elapsed, 3),
        "bytes_per_s": round(stats.get("bytes", 0) / max(elapsed, 1e-9), 1),
    }
    print(
        f"[tokenizer] {info['docs']:,} docs | {info['bytes']:,} bytes | "
        f"{info['chars']:,} chars | vocab {info['vocab_size']:,} "
        f"| EOS {info['eos_token']!r} id {info['eos_token_id']}"
    )
    print(f"[tokenizer] saved -> {args.out}")
    print(f"[tokenizer] sha256 {digest}")
    if getattr(args, "info_out", None):
        os.makedirs(os.path.dirname(os.path.abspath(args.info_out)) or ".", exist_ok=True)
        with open(args.info_out, "w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=2)
            handle.write("\n")
        print(f"[tokenizer] info -> {args.info_out}")
    print(
        f"[tokenizer] train+stream {info['elapsed_s']}s "
        f"({info['bytes_per_s']:,} bytes/s)"
    )
    return info


def _run_main() -> None:
    """Run CLI and bypass HF streaming generator cleanup that can hang shutdown."""
    try:
        main()
    except SystemExit as exc:
        sys.stdout.flush()
        sys.stderr.flush()
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        os._exit(code)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    _run_main()