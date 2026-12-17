"""Tiny CPU end-to-end Stage 4 suite: sweep -> sync -> bench_infer -> compare.

Runs the three main variants (moe_mha mha_ref, moe_gqa gqa2_mla224,
moe_mla gqa2_mla224) with identical hyperparameters and two seeds on a
synthetic 64-vocab memmapped manifest, then runs the inference benchmark and
aggregation/plots. Everything is tiny and CPU-only; T4 numbers still require
Colab. Results land under --root (default results/stage4_cpu).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from colab import sweep as sweep_mod
from src import compare
from src.bench_infer import main as bench_main
from src.data_format import FORMAT_VERSION, atomic_write_json, write_shard

VOCAB = 64
CTX = 8
EMB = 32
HEADS = 4
LAYERS = 2
INNER = 32
KV_RANK = 28
ROPE_DIM = 4
TOTAL_TOKENS = 128
SEEDS = (123, 456)


def make_manifest(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train = rng.integers(0, VOCAB, size=1200)
    val = rng.integers(0, VOCAB, size=240)
    train[::97] = VOCAB - 1
    train_meta = write_shard(str(root / "train_0000.bin"), train, "uint16")
    val_meta = write_shard(str(root / "val.bin"), val, "uint16")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "vocab_size": VOCAB,
        "eos_token_id": VOCAB - 1,
        "tokenizer": "hf",
        "tokenizer_hash": "a" * 64,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": 123,
        "shard_tokens": 1200,
        "target_train_tokens": 1200,
        "target_val_tokens": 240,
        "train_tokens": 1200,
        "val_tokens": 240,
        "shards": [{"path": "train_0000.bin", **train_meta}],
        "val_shard": {"path": "val.bin", **val_meta},
        "status": "complete",
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "d0",
            "train_tokens": 1200,
            "val_tokens": 240,
        },
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    path = root / "manifest.json"
    atomic_write_json(str(path), manifest)
    return str(path)


def run_suite(root: Path, *, seeds=SEEDS, total_tokens=TOTAL_TOKENS) -> dict:
    root = root.resolve()
    if root.exists():
        shutil.rmtree(root)
    data_dir = root / "data"
    manifest = make_manifest(data_dir)
    work = root / "work"
    drive = root / "drive"

    sweep_args = sweep_mod.parse_args(
        [
            "--seeds", *[str(s) for s in seeds],
            "--work-dir", str(work),
            "--drive-root", str(drive),
            "--data-manifest", manifest,
            "--total-tokens", str(total_tokens),
            "--context-length", str(CTX),
            "--emb-dim", str(EMB),
            "--n-heads", str(HEADS),
            "--n-layers", str(LAYERS),
            "--micro-batch", "2",
            "--grad-accum", "1",
            "--global-batch-tokens", "0",
            "--expert-inner-dim", str(INNER),
            "--tiny-experts", "2", "1",
            "--kv-lora-rank-override", str(KV_RANK),
            "--qk-rope-head-dim-override", str(ROPE_DIM),
            "--precision", "fp32",
            "--device", "cpu",
            "--eval-every", "2",
            "--eval-batches", "2",
            "--log-every", "2",
            "--save-every-min", "0",
        ]
    )
    swept = sweep_mod.sweep(sweep_args)
    statuses = {row["run"]: row["status"] for row in swept["runs"]}
    print("sweep statuses:", statuses)
    if any(status != "complete" for status in statuses.values()):
        raise SystemExit(f"sweep did not complete all runs: {statuses}")

    # Collect synced run summaries/JSONL for aggregation.
    agg = root / "results" / "runs"
    agg.mkdir(parents=True, exist_ok=True)
    for row in swept["runs"]:
        sync_dir = Path(row["sync_dir"])
        dst = agg / row["run"]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sync_dir / "summary.json", dst / "summary.json")
        if (sync_dir / "metrics.jsonl").is_file():
            shutil.copy2(sync_dir / "metrics.jsonl", dst / "metrics.jsonl")

    bench_out = root / "results" / "infer_bench.json"
    payload = bench_main(
        [
            "--presets", "mha_ref:mha,gqa2_mla224:gqa,gqa2_mla224:mla",
            "--matching-json", str(root / "results" / "no_matching.json"),
            "--contexts", "8,16,32,64",
            "--batch-sizes", "1,2",
            "--decode-tokens", "4",
            "--mla-decode-mode", "both",
            "--warmup", "1",
            "--dtype", "fp32",
            "--cache-dtype", "fp32",
            "--device", "cpu",
            "--vocab-size", str(VOCAB),
            "--context-length", "16",
            "--emb-dim", str(EMB),
            "--n-heads", str(HEADS),
            "--n-layers", str(LAYERS),
            "--n-experts", "2",
            "--top-k", "1",
            "--expert-inner-dim", str(INNER),
            "--kv-lora-rank", str(KV_RANK),
            "--qk-rope-head-dim", str(ROPE_DIM),
            "--rope-max-len", "80",
            "--out", str(bench_out),
        ]
    )
    print(f"bench rows: {len(payload['rows'])} (oom={sum(1 for r in payload['rows'] if r['oom'])})")

    res = root / "results"
    compare.main(
        [
            "--results-dir", str(agg),
            "--infer-json", str(bench_out),
            "--out-md", str(res / "summary.md"),
            "--out-tex", str(res / "summary.tex"),
            "--out-dir", str(res / "figures"),
        ]
    )
    figures = sorted((res / "figures").glob("*.pdf"))
    for fig in figures:
        with open(fig, "rb") as handle:
            header = handle.read(4)
        if header != b"%PDF":
            raise SystemExit(f"invalid PDF {fig}")
    suite = {
        "runs": statuses,
        "seeds": list(seeds),
        "total_tokens": total_tokens,
        "bench_rows": len(payload["rows"]),
        "bench_oom_rows": sum(1 for r in payload["rows"] if r["oom"]),
        "summary_md": str(res / "summary.md"),
        "summary_tex": str(res / "summary.tex"),
        "figures": [str(f) for f in figures],
        "figure_bytes": {f.name: f.stat().st_size for f in figures},
    }
    with open(res / "suite_summary.json", "w", encoding="utf-8") as handle:
        json.dump(suite, handle, indent=2)
        handle.write("\n")
    return suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results/stage4_cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--total-tokens", type=int, default=TOTAL_TOKENS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    suite = run_suite(
        Path(args.root), seeds=tuple(args.seeds), total_tokens=args.total_tokens
    )
    print(json.dumps(suite, indent=2))
    return suite


if __name__ == "__main__":
    main()