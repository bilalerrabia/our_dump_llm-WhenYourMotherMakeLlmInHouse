"""Tests for bench_train projections/smoke and status/ETA reporting."""

import json
import time
from types import SimpleNamespace

import pytest
import torch

from src import checkpoint as ckpt_ops
from src.bench_train import (
    SyntheticStepSource,
    main as bench_main,
    measure_step_time,
    parse_args as bench_parse_args,
    project_hours,
)
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel
from src.logging_utils import JSONLLogger
from src.status import (
    build_status,
    compute_eta,
    format_status,
    main as status_main,
    rolling_tokens_per_s,
)


def test_project_hours_arithmetic():
    assert project_hours(3_600_000, 1000.0, eval_frac=0.0, restart_buffer=1.0) == pytest.approx(1.0)
    assert project_hours(3_600_000, 1000.0, eval_frac=0.1, restart_buffer=1.2) == pytest.approx(1.32)
    value = project_hours(2_600_000_000, 20_000.0, eval_frac=0.05, restart_buffer=1.2)
    assert value == pytest.approx(2_600_000_000 / 20_000 / 3600 * 1.05 * 1.2)
    with pytest.raises(ValueError):
        project_hours(100, 0)
    with pytest.raises(ValueError):
        project_hours(100, -1)


def test_bench_parse_defaults():
    args = bench_parse_args([])
    assert args.variants == "dense_gqa,moe_gqa,moe_mla"
    assert args.context_length == 512
    assert args.micro_batch == 8
    assert args.grad_accum == 32
    assert args.global_batch_tokens == 131072
    assert args.warmup == 20 and args.steps == 50
    assert args.precision == "fp16"
    assert args.out == "results/time_budget.json"


def test_measure_step_time_tiny_and_synthetic_loader():
    cfg = GPTConfig(
        vocab_size=64,
        context_length=8,
        emb_dim=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="gqa",
        attn_kernel="sdpa",
        expert_inner_dim=32,
    )
    model = GPTModel(cfg)
    loader = SyntheticStepSource(2, 1, 8, 64, seed=1)
    args = SimpleNamespace(
        device="cpu", precision="fp32", micro_batch=2, grad_accum=1,
        context_length=8, lr=1e-3,
    )
    row = measure_step_time(model, loader, args, steps=2, warmup=1)
    assert row["steps"] == 2
    assert row["tokens_per_step"] == 16
    assert row["step_time_s"] > 0
    assert row["tokens_per_s"] > 0
    assert row["peak_memory_allocated_bytes"] == 0
    with pytest.raises(ValueError):
        measure_step_time(model, loader, args, steps=0)


def test_bench_train_cli_cpu_tiny_smoke(tmp_path):
    out = tmp_path / "time_budget.json"
    payload = bench_main(
        [
            "--variants", "dense_gqa,moe_gqa",
            "--device", "cpu",
            "--precision", "fp32",
            "--steps", "2",
            "--warmup", "1",
            "--context-length", "8",
            "--micro-batch", "2",
            "--grad-accum", "1",
            "--global-batch-tokens", "0",
            "--vocab-size", "64",
            "--emb-dim", "32",
            "--n-heads", "4",
            "--n-layers", "1",
            "--expert-inner-dim", "32",
            "--out", str(out),
        ]
    )
    assert out.exists()
    data = json.loads(out.read_text())
    assert len(data["rows"]) == 2
    by_variant = {r["variant"]: r for r in data["rows"]}
    for variant in ("dense_gqa", "moe_gqa"):
        row = by_variant[variant]
        assert row["tokens_per_s"] > 0
        assert row["step_time_s"] > 0
        assert row["total_params"] > 0
        assert row["projected_hours"]["1300000000"] > 0
        assert row["projected_hours"]["2600000000"] > 0
    assert payload["project_tokens"] == [1300000000, 2600000000]


def test_compute_eta_and_rolling_tokens_per_s():
    assert compute_eta(1000, 100) == pytest.approx(10.0)
    assert compute_eta(0, 100) is None
    assert compute_eta(100, 0) is None
    assert compute_eta(100, None) is None

    records = [
        {"type": "train", "step": 1},
        {"type": "eval", "step": 1, "tokens_seen": 100, "tokens_per_s": 10.0},
        {"type": "eval", "step": 2, "tokens_seen": 300, "tokens_per_s": 50.0},
    ]
    rolling = rolling_tokens_per_s(records, window=5)
    # Interval 1: 100 tokens / 10 tok/s = 10s. Interval 2: 200 / 50 = 4s.
    assert rolling == pytest.approx(300.0 / 14.0)
    assert rolling_tokens_per_s([{"type": "train", "step": 1}]) is None


def test_status_build_and_print(tmp_path, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    summary = {
        "status": "running",
        "planned_tokens": 1000,
        "tokens_seen": 300,
        "total_steps_scheduled": 10,
        "eval_every": 2,
        "micro_batch": 2,
        "grad_accum": 1,
        "config": {"context_length": 5},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    logger = JSONLLogger(str(run_dir / "metrics.jsonl"))
    logger.log({"type": "eval", "step": 1, "tokens_seen": 100, "tokens_per_s": 10.0,
                "val_loss": 2.5, "peak_memory_allocated_bytes": 111,
                "peak_memory_reserved_bytes": 222})
    logger.log({"type": "eval", "step": 2, "tokens_seen": 300, "tokens_per_s": 50.0,
                "val_loss": 2.3, "peak_memory_allocated_bytes": 333,
                "peak_memory_reserved_bytes": 444})
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    ckpt_ops.save_checkpoint(str(ckpt_dir / "step_2.pt"), {"step": 2})
    ckpt_ops.update_latest(str(ckpt_dir), str(ckpt_dir / "step_2.pt"), 2)

    info = build_status(str(run_dir))
    assert info["tokens_seen"] == 300
    assert info["remaining_tokens"] == 700
    assert info["rolling_tokens_per_s"] == pytest.approx(300.0 / 14.0)
    assert info["eta_s"] == pytest.approx(700.0 / (300.0 / 14.0))
    assert info["best_val_loss"] == pytest.approx(2.3)
    assert info["last_val_loss"] == pytest.approx(2.3)
    assert info["next_eval_step"] == 4
    assert info["last_checkpoint"]["step"] == 2
    assert info["last_checkpoint"]["age_s"] >= 0
    assert info["peak_memory_allocated_bytes"] == 333

    text = format_status(info)
    assert "rolling tokens/s" in text
    assert "ETA:" in text
    assert "next eval step: 4" in text

    info2 = status_main(["--run-dir", str(run_dir), "--json"])
    json.dumps(info2, default=str)
    text_out = capsys.readouterr().out
    assert "run_dir" in text_out
    status_main(["--run-dir", str(run_dir)])
    printed = capsys.readouterr().out
    assert "ETA:" in printed and "best val loss" in printed

    info_override = build_status(str(run_dir), total_tokens=1300)
    assert info_override["remaining_tokens"] == 1000
    assert info_override["eta_s"] == pytest.approx(1000.0 / (300.0 / 14.0))


def test_status_empty_run_dir(tmp_path):
    info = build_status(str(tmp_path))
    assert info["status"] in {"unknown", "running"}
    assert info["tokens_seen"] == 0
    assert info["eta_s"] is None
    assert "ETA:" in format_status(info)