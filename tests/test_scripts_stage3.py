"""CPU tiny tests for scripts/t4_smoke.py and scripts/lr_pilot.py."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.data_format import FORMAT_VERSION, atomic_write_json, write_shard
from scripts.t4_smoke import main as t4_main, parse_args as t4_parse_args
from scripts.lr_pilot import main as lr_main


def _manifest(root: Path, shard_length=600, val_length=200, vocab=64):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    train = rng.integers(0, vocab, size=shard_length)
    val = rng.integers(0, vocab, size=val_length)
    train[::83] = vocab - 1
    train_meta = write_shard(str(root / "train_0000.bin"), train, "uint16")
    val_meta = write_shard(str(root / "val.bin"), val, "uint16")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "vocab_size": vocab,
        "eos_token_id": vocab - 1,
        "tokenizer": "hf",
        "tokenizer_hash": "b" * 64,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": 123,
        "shard_tokens": shard_length,
        "target_train_tokens": shard_length,
        "target_val_tokens": val_length,
        "train_tokens": shard_length,
        "val_tokens": val_length,
        "shards": [{"path": "train_0000.bin", **train_meta}],
        "val_shard": {"path": "val.bin", **val_meta},
        "status": "complete",
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "d0",
            "train_tokens": shard_length,
            "val_tokens": val_length,
        },
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    path = root / "manifest.json"
    atomic_write_json(str(path), manifest)
    return str(path)


def test_t4_smoke_parse_defaults():
    args = t4_parse_args([])
    assert args.steps == 30
    assert args.context_length == 512
    assert args.vocab_size == 8192
    assert args.emb_dim == 768 and args.n_layers == 21 and args.n_heads == 12
    assert args.grad_accum == 32 and args.micro_batch == 8
    assert args.precision == "fp16"
    assert args.n_kv_heads == 2
    assert args.kv_lora_rank == 224 and args.qk_rope_head_dim == 32
    assert args.n_experts == 4 and args.top_k == 2


def test_t4_smoke_cpu_tiny_resume_cycle(tmp_path):
    out_dir = tmp_path / "t4"
    payload = t4_main(
        [
            "--device", "cpu",
            "--precision", "fp32",
            "--steps", "2",
            "--context-length", "8",
            "--micro-batch", "2",
            "--grad-accum", "1",
            "--global-batch-tokens", "0",
            "--vocab-size", "64",
            "--emb-dim", "32",
            "--n-heads", "4",
            "--n-layers", "1",
            "--expert-inner-dim-gqa", "32",
            "--expert-inner-dim-mla", "32",
            "--kv-lora-rank", "8",
            "--qk-rope-head-dim", "4",
            "--eval-batches", "1",
            "--log-every", "1",
            "--save-every-min", "0",
            "--lr", "1e-3",
            "--out-dir", str(out_dir),
        ]
    )
    assert len(payload["rows"]) == 2
    assert {r["variant"] for r in payload["rows"]} == {"gqa_moe", "mla_moe"}
    for row in payload["rows"]:
        assert row["tokens_seen"] == 2 * 2 * 1 * 8
        assert row["resume_cycle_ok"] is True
        assert row["overflow_happened"] is False
        assert row["overflow_count"] == 0
        assert row["final_val_loss"] is not None
        assert row["grad_norm"] is not None and row["tokens_per_s"] > 0
        assert any("sdpa" in b for b in row["attn_backends"])
        assert row["peak_memory_allocated_bytes"] == 0
    assert (out_dir / "t4_smoke_results.json").exists()
    # Each variant wrote checkpoints (resume cycle) and logs.
    for variant in ("gqa_moe", "mla_moe"):
        run_dir = out_dir / variant
        assert (run_dir / "checkpoints" / "latest.json").exists()
        assert (run_dir / "metrics.jsonl").exists()


def test_lr_pilot_cpu_tiny_three_runs_and_resume_skip(tmp_path):
    manifest = _manifest(tmp_path / "data")
    out_dir = tmp_path / "lr_pilot"
    argv = [
        "--data-manifest", manifest,
        "--out-dir", str(out_dir),
        "--total-tokens", "128",
        "--context-length", "8",
        "--micro-batch", "2",
        "--grad-accum", "1",
        "--global-batch-tokens", "0",
        "--emb-dim", "32",
        "--n-heads", "4",
        "--n-layers", "1",
        "--expert-inner-dim", "32",
        "--device", "cpu",
        "--precision", "fp32",
        "--eval-every", "4",
        "--eval-batches", "1",
        "--log-every", "4",
        "--save-every-min", "0",
    ]
    summary = lr_main(argv)
    assert len(summary["rows"]) == 3
    assert len({row["lr"] for row in summary["rows"]}) == 3
    for row in summary["rows"]:
        assert row["status"] == "complete"
        assert row["tokens_seen"] == 128
        assert row["final_val_loss"] is not None
        assert Path(row["metrics_jsonl"]).exists()
        payload = json.loads(Path(row["summary_json"]).read_text())
        assert payload["status"] == "complete"
    assert (out_dir / "lr_pilot_summary.json").exists()
    # Re-running skips completed LRs and keeps JSONL contents unchanged.
    before = {
        row["tag"]: Path(row["metrics_jsonl"]).read_text()
        for row in summary["rows"]
    }
    summary2 = lr_main(argv)
    for row in summary2["rows"]:
        assert row["status"] == "complete"
        assert Path(row["metrics_jsonl"]).read_text() == before[row["tag"]]