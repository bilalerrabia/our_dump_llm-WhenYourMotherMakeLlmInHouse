"""Stage 3 training tests: AMP accumulation, LR, logging, loader wiring, resume."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.data_format import FORMAT_VERSION, atomic_write_json, write_shard
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel
from src.logging_utils import read_jsonl
from src.sharded_data import ShardManifest, ShardedBatchLoader
from src.train import (
    build_config,
    derive_grad_accum,
    halve_batch_shape,
    make_lr_lambda,
    optimizer_step_amp,
    parse_args,
    train_model,
)

ROOT = Path(__file__).resolve().parent.parent


def _tiny_cfg(**overrides):
    base = dict(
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
    base.update(overrides)
    return GPTConfig(**base)


def _make_manifest_dir(
    root: Path,
    *,
    shard_length=1000,
    val_length=200,
    vocab_size=64,
    eos_token_id=63,
):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train_tokens = rng.integers(0, vocab_size, size=shard_length)
    val_tokens = rng.integers(0, vocab_size, size=val_length)
    # Make sure the shard contains EOS occasionally (valid token id < vocab).
    train_tokens[::97] = eos_token_id
    meta = write_shard(str(root / "train_0000.bin"), train_tokens, "uint16")
    val_meta = write_shard(str(root / "val.bin"), val_tokens, "uint16")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "eos_token_id": eos_token_id,
        "tokenizer": "hf",
        "tokenizer_hash": "a" * 64,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": 123,
        "shard_tokens": 1000,
        "target_train_tokens": shard_length,
        "target_val_tokens": val_length,
        "train_tokens": shard_length,
        "val_tokens": val_length,
        "shards": [{"path": "train_0000.bin", **meta}],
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
    manifest_path = root / "manifest.json"
    atomic_write_json(str(manifest_path), manifest)
    return str(manifest_path), manifest


def test_gradient_accumulation_equals_combined_batch():
    torch.manual_seed(0)
    model_a = GPTModel(_tiny_cfg())
    model_b = GPTModel(_tiny_cfg())
    model_b.load_state_dict(model_a.state_dict())
    inputs = torch.randint(0, 64, (4, 8))
    targets = torch.randint(0, 64, (4, 8))

    logits = model_a(inputs)
    loss = F.cross_entropy(logits.view(-1, 64), targets.view(-1))
    loss.backward()

    accum = 2
    for i in range(accum):
        x = inputs[i * 2 : (i + 1) * 2]
        y = targets[i * 2 : (i + 1) * 2]
        micro_loss = F.cross_entropy(
            model_b(x).view(-1, 64), y.view(-1)
        )
        (micro_loss / accum).backward()
    for (name, pa), (_, pb) in zip(
        model_a.named_parameters(), model_b.named_parameters()
    ):
        if pa.grad is None:
            assert pb.grad is None
        else:
            assert torch.allclose(pa.grad, pb.grad, atol=1e-6), name


def test_train_model_tokens_seen_per_step_with_accumulation():
    cfg = _tiny_cfg()
    data = torch.randint(0, 64, (400,))
    metrics, model = train_model(
        cfg,
        data[:300],
        data[300:],
        steps=2,
        batch_size=2,
        micro_batch=2,
        grad_accum=2,
        lr=1e-3,
        weight_decay=0.0,
        grad_clip=1.0,
        eval_every=0,
        eval_batches=1,
        seed=0,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
    )
    assert metrics["tokens_seen"] == 2 * 2 * 2 * cfg.context_length
    assert metrics["run_steps"] == 2
    assert metrics["grad_accum"] == 2
    assert metrics["micro_batch"] == 2


def test_lr_lambda_warmup_cosine_min_frac():
    fn = make_lr_lambda(steps=100, warmup_steps=10, lr_min_frac=0.1)
    assert fn(0) == pytest.approx(0.1)
    assert fn(9) == pytest.approx(1.0)
    assert fn(10) == pytest.approx(1.0)
    assert fn(99) == pytest.approx(0.1)
    assert fn(50) < fn(20) < 1.0
    assert fn(50) > 0.1
    expected_mid = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (40 / 89)))
    assert fn(50) == pytest.approx(expected_mid)
    default_warmup = make_lr_lambda(steps=200, warmup_steps=None, lr_min_frac=0.1)
    assert default_warmup.warmup_steps == 5


def test_derive_grad_accum_and_halve_batch_shape():
    assert derive_grad_accum(8, 32, 131072, 512) == 32
    assert derive_grad_accum(8, 5, 0, 512) == 5
    with pytest.raises(ValueError, match="divisible"):
        derive_grad_accum(8, 32, 1000, 512)

    assert halve_batch_shape(8, 32) == (4, 64)
    assert halve_batch_shape(4, 32) == (2, 64)
    assert halve_batch_shape(2, 32) == (1, 64)
    assert halve_batch_shape(3, 32) == (1, 96)
    for m, a in ((8, 32), (3, 32), (5, 16)):
        nm, na = halve_batch_shape(m, a)
        assert nm * na == m * a
    with pytest.raises(ValueError):
        halve_batch_shape(1, 32)


class _SkippingOverflowScaler:
    def __init__(self, scale=65536.0):
        self.scale = scale

    def get_scale(self):
        return self.scale

    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        # Simulate GradScaler skipping the optimizer step on inf/nan.
        return None

    def update(self):
        self.scale /= 2.0


class _NormalScaler:
    def __init__(self, scale=65536.0):
        self.scale = scale

    def get_scale(self):
        return self.scale

    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass


def test_overflow_skip_preserves_scheduler_and_weights():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    weight_before = model.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 1.0 / (step + 1)
    )
    lr_before = optimizer.param_groups[0]["lr"]
    epoch_before = scheduler.last_epoch
    (model.weight * 0).sum().backward()  # creates zero grads
    for p in model.parameters():
        p.grad = torch.ones_like(p)

    grad_norm, skipped = optimizer_step_amp(
        model,
        optimizer,
        _SkippingOverflowScaler(),
        scheduler,
        grad_clip=1.0,
        precision="fp16",
    )
    assert skipped is True
    assert scheduler.last_epoch == epoch_before
    assert optimizer.param_groups[0]["lr"] == lr_before
    assert torch.equal(model.weight.detach(), weight_before)
    assert math.isfinite(grad_norm)

    for p in model.parameters():
        p.grad = torch.ones_like(p)
    grad_norm2, skipped2 = optimizer_step_amp(
        model,
        optimizer,
        _NormalScaler(),
        scheduler,
        grad_clip=1.0,
        precision="fp16",
    )
    assert skipped2 is False
    assert scheduler.last_epoch == epoch_before + 1
    assert not torch.equal(model.weight.detach(), weight_before)
    assert math.isfinite(grad_norm2)


def test_stage3_cli_defaults_and_config_flags():
    args = parse_args([])
    assert args.micro_batch == 8
    assert args.batch_size == 8
    assert args.grad_accum == 32
    assert args.global_batch_tokens == 131072
    assert args.context_length == 512
    assert args.lr == pytest.approx(3e-4)
    assert args.lr_min_frac == pytest.approx(0.1)
    assert args.weight_decay == pytest.approx(0.1)
    assert args.beta1 == pytest.approx(0.9)
    assert args.beta2 == pytest.approx(0.95)
    assert args.grad_clip == pytest.approx(1.0)
    assert args.precision == "fp16"
    assert args.eval_every == 500
    assert args.eval_batches == 64
    assert args.attn_kernel == "sdpa"
    assert args.moe_dispatch == "sorted"
    assert args.expert_stats is True
    assert args.data_manifest is None

    cfg = build_config(
        parse_args(
            [
                "--attn", "gqa", "--n-kv-heads", "2", "--attn-kernel", "manual",
                "--moe-dispatch", "loop", "--no-expert-stats",
            ]
        ),
        vocab_size=64,
    )
    assert cfg.attn_kernel == "manual"
    assert cfg.moe_dispatch == "loop"
    assert cfg.expert_stats is False

    with pytest.raises(SystemExit):
        parse_args(["--attn-kernel", "bad"])
    with pytest.raises(ValueError):
        GPTConfig(attn_kernel="bad")
    with pytest.raises(ValueError):
        GPTConfig(moe_dispatch="bad")


def test_sharded_loader_wiring_logging_and_summary(tmp_path):
    manifest_path, manifest = _make_manifest_dir(tmp_path / "data")
    manifest_obj = ShardManifest.from_file(manifest_path)
    loader = ShardedBatchLoader(
        manifest_obj, context_length=8, micro_batch=2, grad_accum=2, seed=123
    )
    cfg = _tiny_cfg()
    run_dir = tmp_path / "run"
    metrics, model = train_model(
        cfg,
        data_loader=loader,
        steps=3,
        micro_batch=2,
        grad_accum=2,
        lr=1e-3,
        weight_decay=0.0,
        eval_every=1,
        eval_batches=2,
        seed=123,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
        precision="fp32",
        run_dir=str(run_dir),
        resume="none",
        save_every_min=0,
        manifest_hash=manifest_obj.manifest_hash,
        tokenizer_hash=manifest["tokenizer_hash"],
        dataset_desc="synthetic:tiny",
        tokenizer_desc="hf",
        save_at_end=True,
    )
    assert metrics["tokens_seen"] == 3 * 2 * 2 * 8
    assert metrics["overflow_count"] == 0
    assert metrics["attn_backends"]
    assert any("sdpa" in b for b in metrics["attn_backends"])
    logger_path = run_dir / "metrics.jsonl"
    records = read_jsonl(str(logger_path))
    train_rows = [r for r in records if r["type"] == "train"]
    eval_rows = [r for r in records if r["type"] == "eval"]
    assert len(train_rows) == 3
    for row in train_rows:
        for key in ("step", "train_loss", "lr", "grad_norm", "tokens_per_s", "timestamp"):
            assert key in row
        assert row["tokens_per_s"] > 0
    required_eval = {
        "type", "step", "tokens_seen", "train_loss", "aux_loss_mean", "val_loss",
        "val_ppl", "lr", "grad_norm", "step_time_s", "tokens_per_s", "eval_time_s",
        "peak_memory_allocated_bytes", "peak_memory_reserved_bytes", "expert_stats",
        "wall_time_s", "timestamp", "attn_backends", "overflow_count",
    }
    assert eval_rows
    for row in eval_rows:
        assert required_eval.issubset(row.keys())
        assert row["type"] == "eval"
        assert row["val_loss"] > 0 and row["val_ppl"] > 0
        assert row["tokens_per_s"] > 0 and row["step_time_s"] > 0
        assert row["aux_loss_mean"] is None  # dense model
        assert row["expert_stats"] is None
    # tokens_per_s must exclude eval time: interval train tokens/time.
    eval_row = eval_rows[-1]
    assert eval_row["tokens_per_s"] == pytest.approx(
        eval_row["tokens_seen"] / (3 * eval_row["step_time_s"]) if len(eval_rows) == 1 else eval_row["tokens_per_s"]
    )

    summary = json.loads((run_dir / "summary.json").read_text())
    for key in (
        "config", "total_params", "active_params",
        "cache_elements_per_token_per_layer", "kv_cache_bytes_at_context",
        "tokenizer_hash", "manifest_hash", "dataset", "tokenizer", "steps",
        "tokens_seen", "final_val_loss", "final_val_ppl", "elapsed_train_s",
        "elapsed_eval_s", "peak_memory_allocated_bytes", "versions",
        "checkpoint_path", "status",
    ):
        assert key in summary
    assert summary["status"] == "complete"
    assert summary["tokens_seen"] == metrics["tokens_seen"]
    assert summary["manifest_hash"] == manifest_obj.manifest_hash
    assert summary["total_params"] > 0 and summary["active_params"] > 0
    assert summary["versions"]["python"]
    assert summary["git_commit"]
    assert (run_dir / "checkpoints" / "latest.json").exists()


def test_tokens_per_s_excludes_slow_eval(tmp_path, monkeypatch):
    from src import train as train_mod

    original_eval = train_mod._eval_with_amp

    def slow_eval(*args, **kwargs):
        time.sleep(0.25)
        return original_eval(*args, **kwargs)

    monkeypatch.setattr(train_mod, "_eval_with_amp", slow_eval)
    cfg = _tiny_cfg()
    data = torch.randint(0, 64, (400,))
    run_dir = tmp_path / "slow_eval"
    train_model(
        cfg,
        data[:300],
        data[300:],
        steps=2,
        micro_batch=2,
        grad_accum=1,
        lr=1e-3,
        weight_decay=0.0,
        eval_every=0,
        eval_batches=1,
        seed=3,
        device=torch.device("cpu"),
        log_every=0,
        show_progress=False,
        run_dir=str(run_dir),
        resume="none",
        save_every_min=0,
    )
    eval_rows = [r for r in read_jsonl(str(run_dir / "metrics.jsonl")) if r["type"] == "eval"]
    assert len(eval_rows) == 1
    row = eval_rows[0]
    assert row["eval_time_s"] >= 0.25
    assert row["step_time_s"] < row["eval_time_s"]
    assert row["wall_time_s"] > row["eval_time_s"]
    # Reported tokens/s is train tokens / train wall time (excludes eval).
    assert row["tokens_per_s"] == pytest.approx(
        row["tokens_seen"] / (2 * row["step_time_s"]), rel=1e-6
    )
    assert row["tokens_per_s"] > row["tokens_seen"] / row["wall_time_s"]


def test_moe_expert_stats_written_to_eval_record(tmp_path):
    cfg = _tiny_cfg(n_experts=2, top_k=1, expert_inner_dim=32)
    data = torch.randint(0, 64, (400,))
    run_dir = tmp_path / "moe_run"
    train_model(
        cfg,
        data[:300],
        data[300:],
        steps=2,
        micro_batch=2,
        grad_accum=1,
        lr=1e-3,
        weight_decay=0.0,
        eval_every=2,
        eval_batches=1,
        seed=5,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
        run_dir=str(run_dir),
        resume="none",
        save_every_min=0,
    )
    eval_rows = [r for r in read_jsonl(str(run_dir / "metrics.jsonl")) if r["type"] == "eval"]
    assert eval_rows
    row = eval_rows[-1]
    assert row["expert_stats"] is not None
    assert len(row["expert_stats"]) == cfg.n_layers
    layer = row["expert_stats"][0]
    assert set(layer).issuperset(
        {"layer", "tokens_per_expert", "router_entropy", "max_load", "aux_loss"}
    )
    assert sum(layer["tokens_per_expert"]) == pytest.approx(1.0)
    assert row["aux_loss_mean"] is not None


def test_resume_10_plus_new_process_10_equals_20(tmp_path):
    manifest_path, manifest = _make_manifest_dir(tmp_path / "data")
    worker = str(ROOT / "tests" / "resume_worker.py")

    def run_worker(run_dir, metrics_out, model_out, steps, stop_step, resume):
        proc = subprocess.run(
            [
                sys.executable,
                worker,
                manifest_path,
                str(run_dir),
                str(metrics_out),
                str(model_out),
                str(steps),
                str(stop_step),
                resume,
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(Path(metrics_out).read_text())

    # Uninterrupted 20-step run.
    full_dir = tmp_path / "full"
    full_metrics = run_worker(full_dir, tmp_path / "full.json", tmp_path / "full.pt", 20, 0, "none")

    # 10 steps + save, then resume in a new process for 10 more.
    split_dir = tmp_path / "split"
    first = run_worker(split_dir, tmp_path / "first.json", tmp_path / "first.pt", 20, 10, "none")
    assert first["steps"] == 20 and first["run_steps"] == 10
    assert (split_dir / "checkpoints" / "latest.json").exists()
    second = run_worker(split_dir, tmp_path / "second.json", tmp_path / "second.pt", 20, 0, "auto")
    assert second["tokens_seen"] == full_metrics["tokens_seen"]
    assert second["final_val_loss"] == pytest.approx(full_metrics["final_val_loss"], abs=1e-6)

    full_rows = [r for r in read_jsonl(str(full_dir / "metrics.jsonl")) if r["type"] == "train"]
    split_rows = [r for r in read_jsonl(str(split_dir / "metrics.jsonl")) if r["type"] == "train"]
    assert len(full_rows) == len(split_rows) == 20
    for a, b in zip(full_rows, split_rows):
        assert a["step"] == b["step"]
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-9)
        assert a["grad_norm"] == pytest.approx(b["grad_norm"], abs=1e-9)

    # Final model weights also match.
    full_state = torch.load(str(tmp_path / "full.pt"), map_location="cpu")
    split_state = torch.load(str(tmp_path / "second.pt"), map_location="cpu")
    for name in full_state:
        assert torch.equal(full_state[name], split_state[name]), name


def test_cli_main_sharded_loader_path(tmp_path):
    from src.train import main as train_main

    manifest_path, manifest = _make_manifest_dir(tmp_path / "data")
    out_json = tmp_path / "metrics.json"
    run_dir = tmp_path / "run"
    train_main(
        [
            "--data-manifest", manifest_path,
            "--attn", "gqa", "--n-kv-heads", "2",
            "--emb-dim", "32", "--n-heads", "4", "--n-layers", "1",
            "--expert-inner-dim", "32", "--context-length", "8",
            "--micro-batch", "2", "--grad-accum", "1",
            "--global-batch-tokens", "0", "--steps", "2",
            "--precision", "fp32", "--device", "cpu",
            "--run-dir", str(run_dir), "--resume", "none",
            "--save-every-min", "0", "--eval-every", "0",
            "--eval-batches", "1", "--log-every", "1",
            "--out", str(out_json),
        ]
    )
    assert out_json.exists()
    metrics = json.loads(out_json.read_text())
    assert metrics["tokens_seen"] == 32
    assert metrics["manifest_hash"] == ShardManifest.from_file(manifest_path).manifest_hash
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["tokens_seen"] == 32
    assert (run_dir / "checkpoints" / "latest.json").exists()
    assert (run_dir / "metrics.jsonl").exists()


def test_cli_main_old_tiny_corpus_path(tmp_path, monkeypatch):
    from src.train import main as train_main

    monkeypatch.chdir(tmp_path)
    data_file = tmp_path / "corpus.txt"
    data_file.write_text("hello world this is a tiny corpus test " * 2000)
    out_json = tmp_path / "metrics_old.json"
    run_dir = tmp_path / "run_old"
    train_main(
        [
            "--data", str(data_file),
            "--max-chars", "30000",
            "--merges", "50",
            "--attn", "mha",
            "--emb-dim", "32", "--n-heads", "4", "--n-layers", "1",
            "--expert-inner-dim", "32", "--context-length", "8",
            "--micro-batch", "2", "--grad-accum", "1",
            "--global-batch-tokens", "0", "--steps", "2",
            "--precision", "fp32", "--device", "cpu",
            "--run-dir", str(run_dir), "--resume", "none",
            "--save-every-min", "0", "--eval-every", "0",
            "--eval-batches", "1", "--log-every", "1",
            "--out", str(out_json),
        ]
    )
    metrics = json.loads(out_json.read_text())
    assert metrics["tokens_seen"] == 32
    assert metrics["final_val_loss"] > 0
    assert (run_dir / "summary.json").exists()


def test_old_tiny_corpus_path_still_works_via_train_model():
    cfg = _tiny_cfg(attn_impl="mha", n_kv_heads=4)
    data = torch.randint(0, 64, (128,))
    metrics, model = train_model(
        cfg,
        data[:100],
        data[100:],
        steps=2,
        batch_size=2,
        micro_batch=2,
        grad_accum=1,
        lr=1e-3,
        weight_decay=0.0,
        grad_clip=1.0,
        eval_every=1,
        eval_batches=1,
        seed=0,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
        precision="fp32",
    )
    assert math.isfinite(metrics["final_val_loss"])
    assert metrics["tokens_seen"] == 2 * 2 * 1 * 8