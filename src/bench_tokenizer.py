"""Tokenizer throughput benchmark: HF encode_batch vs the repo BPE encoder.

The repo encoder is ``src.tokenizer.Tokenizer`` with the rank-priority
``encode_batch_fast`` method, loaded with the same merges as the HF tokenizer so
both encode the identical 10 MB text sample.

Examples:
    python -m src.bench_tokenizer --tokenizer-path artifacts/tokenizer.json
    python -m src.bench_tokenizer --text-file sample.txt --sample-mb 1 --tokenizer-path tok.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.hf_tokenizer import load_tokenizer, sha256_file, tokenizer_info
from src.tokenizer import Tokenizer, BASE_VOCAB_SIZE

DEFAULT_OUT = "results/tokenizer_bench.json"


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level alphabet: byte value -> printable unicode char."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def repo_tokenizer_from_hf(hf_tokenizer) -> tuple[Tokenizer, list[int]]:
    """Build a repo ``Tokenizer`` with the same merges as a byte-level HF BPE.

    Returns ``(repo_tokenizer, canonical_to_hf)`` where ``canonical_to_hf[id]``
    maps a repo token id (bytes 0..255, merges 256..) to the HF vocab id.
    """
    payload = json.loads(hf_tokenizer.to_str())
    model = payload.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError(f"expected a BPE tokenizer, got {model.get('type')!r}")
    vocab: dict[str, int] = model["vocab"]
    merges = model["merges"]
    byte_to_char = bytes_to_unicode()
    char_to_byte = {char: byte for byte, char in byte_to_char.items()}

    base_hf: dict[int, int] = {}
    for symbol, hf_id in vocab.items():
        if len(symbol) == 1 and symbol in char_to_byte:
            base_hf[char_to_byte[symbol]] = hf_id
    if len(base_hf) != BASE_VOCAB_SIZE:
        raise ValueError(
            f"byte-level alphabet incomplete: got {len(base_hf)} of {BASE_VOCAB_SIZE}"
        )
    canonical_to_hf = [base_hf[i] for i in range(BASE_VOCAB_SIZE)]
    canonical_symbol: dict[str, int] = {
        char: byte for byte, char in byte_to_char.items()
    }

    repo = Tokenizer()
    repo.map_replace = {}
    for index, entry in enumerate(merges):
        if isinstance(entry, str):
            parts = entry.split(" ")
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            parts = list(entry)
        else:
            raise ValueError(f"unexpected merge entry at {index}: {entry!r}")
        if len(parts) != 2:
            raise ValueError(f"unexpected merge entry at {index}: {entry!r}")
        left_symbol, right_symbol = parts
        if left_symbol not in canonical_symbol or right_symbol not in canonical_symbol:
            raise ValueError(f"merge {index} references an unknown symbol: {entry!r}")
        merged_symbol = left_symbol + right_symbol
        if merged_symbol not in vocab:
            raise ValueError(f"merge {index} token missing from vocab: {merged_symbol!r}")
        new_id = BASE_VOCAB_SIZE + index
        repo.map_replace[new_id] = (
            canonical_symbol[left_symbol],
            canonical_symbol[right_symbol],
        )
        canonical_symbol[merged_symbol] = new_id
        canonical_to_hf.append(vocab[merged_symbol])
    return repo, canonical_to_hf


def load_sample(
    *,
    text_file: str | None,
    dataset: str,
    dataset_config: str,
    split: str,
    sample_bytes: int,
    max_docs: int | None,
) -> dict:
    if text_file is not None:
        with open(text_file, "r", encoding="utf-8") as handle:
            text = handle.read()
        raw = text.encode("utf-8")
        if len(raw) > sample_bytes:
            text = raw[:sample_bytes].decode("utf-8", errors="ignore")
            raw = text.encode("utf-8")
        docs = [text]
        source = text_file
    else:
        from datasets import load_dataset

        stream = load_dataset(
            dataset, name=dataset_config, split=split, streaming=True
        )
        docs = []
        total_bytes = 0
        for record in stream:
            text = record.get("text")
            if not isinstance(text, str):
                continue
            docs.append(text)
            total_bytes += len(text.encode("utf-8"))
            if max_docs is not None and len(docs) >= max_docs:
                break
            if total_bytes >= sample_bytes:
                break
        source = f"{dataset}:{dataset_config}:{split}"
    if not docs:
        raise SystemExit("empty benchmark sample")
    return {
        "source": source,
        "docs": len(docs),
        "bytes": sum(len(d.encode("utf-8")) for d in docs),
        "chars": sum(len(d) for d in docs),
        "documents": docs,
    }


def _row(name: str, tokens: int, chars: int, seconds: float, docs: int) -> dict:
    return {
        "name": name,
        "docs": docs,
        "tokens": tokens,
        "chars": chars,
        "seconds": round(seconds, 6),
        "tokens_per_s": round(tokens / max(seconds, 1e-9), 1),
        "chars_per_s": round(chars / max(seconds, 1e-9), 1),
    }


def bench_tokenizers(
    hf_tokenizer,
    repo_tokenizer: Tokenizer,
    canonical_to_hf: list[int],
    docs: list[str],
    *,
    naive_max_chars: int = 0,
) -> dict:
    chars = sum(len(d) for d in docs)
    n_docs = len(docs)

    started = time.perf_counter()
    hf_outputs = hf_tokenizer.encode_batch(docs, add_special_tokens=False)
    hf_seconds = time.perf_counter() - started
    hf_tokens = sum(len(encoding.ids) for encoding in hf_outputs)
    results = {
        "hf_encode_batch": _row(
            "hf_tokenizers.encode_batch", hf_tokens, chars, hf_seconds, n_docs
        )
    }

    started = time.perf_counter()
    repo_outputs = repo_tokenizer.encode_batch_fast(docs)
    repo_seconds = time.perf_counter() - started
    repo_tokens = sum(len(ids) for ids in repo_outputs)
    results["repo_bpe_rank_priority"] = _row(
        "src.tokenizer.Tokenizer.encode_batch_fast",
        repo_tokens,
        chars,
        repo_seconds,
        n_docs,
    )

    # Correctness probe: repo ids mapped to HF ids must match HF encoding.
    probe = "\n".join(docs)[:512]
    repo_probe = repo_tokenizer.encode_fast(probe)
    hf_probe = hf_tokenizer.encode(probe, add_special_tokens=False).ids
    mapped = [canonical_to_hf[i] for i in repo_probe]
    matches = mapped == hf_probe
    if not matches:
        raise RuntimeError(
            "repo rank-priority encoder does not match HF encoding on the probe"
        )
    checks = {
        "repo_matches_hf": matches,
        "probe_chars": len(probe),
        "probe_tokens": len(hf_probe),
        "same_token_count_on_sample": repo_tokens == hf_tokens,
    }

    if naive_max_chars > 0:
        prefix = ""
        for doc in docs:
            if len(prefix) >= naive_max_chars:
                break
            prefix += doc[: naive_max_chars - len(prefix)]
        started = time.perf_counter()
        naive_ids = repo_tokenizer.encode(prefix)
        naive_seconds = time.perf_counter() - started
        row = _row(
            "src.tokenizer.Tokenizer.encode (legacy)",
            len(naive_ids),
            len(prefix),
            naive_seconds,
            1,
        )
        row["measured_chars"] = len(prefix)
        row["extrapolated_seconds_for_full_sample"] = round(
            (naive_seconds / max(len(prefix), 1)) * chars, 1
        )
        results["repo_bpe_legacy_naive"] = row
    return {"results": results, "checks": checks}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-path", required=False, default=None)
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset-config", default="sample-10BT")
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-mb", type=float, default=10.0)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--naive-max-chars", type=int, default=0)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if not args.tokenizer_path:
        raise SystemExit("--tokenizer-path is required")
    sample = load_sample(
        text_file=args.text_file,
        dataset=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        sample_bytes=int(args.sample_mb * 1_000_000),
        max_docs=args.max_docs,
    )
    docs = sample.pop("documents")
    hf_tokenizer = load_tokenizer(args.tokenizer_path)
    info = tokenizer_info(hf_tokenizer)
    repo_tokenizer, canonical_to_hf = repo_tokenizer_from_hf(hf_tokenizer)
    bench = bench_tokenizers(
        hf_tokenizer,
        repo_tokenizer,
        canonical_to_hf,
        docs,
        naive_max_chars=args.naive_max_chars,
    )
    try:
        import numpy
        import tokenizers

        versions = {
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
            "numpy": numpy.__version__,
            "platform": platform.platform(),
        }
    except Exception:  # pragma: no cover - informational only
        versions = {"python": platform.python_version()}
    payload = {
        "sample": sample,
        "tokenizer": {
            "path": args.tokenizer_path,
            "sha256": sha256_file(args.tokenizer_path),
            **info,
        },
        **bench,
        "versions": versions,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(
        f"[bench] sample {sample['bytes']:,} bytes / {sample['chars']:,} chars "
        f"/ {sample['docs']} docs"
    )
    for name, row in payload["results"].items():
        print(
            f"[bench] {name}: {row['tokens']:,} tokens in {row['seconds']:.4f}s "
            f"= {row['tokens_per_s']:,} tok/s, {row['chars_per_s']:,} chars/s"
        )
    print(f"[bench] repo matches HF on probe: {payload['checks']['repo_matches_hf']}")
    print(f"[bench] json -> {args.out}")
    return payload


if __name__ == "__main__":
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