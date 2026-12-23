"""Colab T4 fp16 smoke script (Stage 3 item 9).

For GQA-MoE and MLA-MoE at the real config (default vocab 8192, context 512,
matched primary preset), runs 30 fp16 optimizer steps as two halves: the first
half saves a checkpoint and the second resumes it in a fresh loader/model
instance (one resume cycle). Prints loss, grad norm, tokens/s, peak memory,
SDPA backend(s) and whether any GradScaler overflow occurred.

Example (Colab T4, synthetic shard if --data-manifest omitted):
    python scripts/t4_smoke.py --data-manifest /content/data/manifest.json \
        --device cuda --precision fp16

CPU tiny smoke:
    python scripts/t4_smoke.py --device cpu --precision fp32 --steps 2 \
        --context-length 8 --micro-batch 2 --grad-accum 1 \
        --global-batch-tokens 0 --vocab-size 64 --emb-dim 32 --n-heads 4 \
        --n-layers 1 --expert-inner-dim-gqa 32 --expert-inner-dim-mla 32 \
        --kv-lora-rank 8 --qk-rope-head-dim 4 --eval-batches 1 \
        --out-dir /tmp/t4_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_format import (
    FORMAT_VERSION,
    atomic_write_json,
    resolve_dtype,
    write_shard,
)
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.presets import PRIMARY_PAIR, attention_kwargs
from src.logging_utils import read_jsonl
from src.match_configs import match_inner_dim
from src.sharded_data import ShardManifest, ShardedBatchLoader
from src.train import derive_grad_accum, train_model


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_synthetic_manifest(
    out_dir: str,
    *,
    vocab_size: int,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    context_length: int,
    eval_batches: int,
    seed: int,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    step_windows = micro_batch * grad_accum
    train_windows = steps * step_windows + max(4, step_windows)
    train_len = train_windows * context_length + 1
    val_windows = eval_batches * micro_batch + 4
    val_len = val_windows * context_length + 1
    dtype_name = resolve_dtype("auto", vocab_size)
    train_tokens = rng.integers(0, vocab_size, size=train_len, dtype=np.int64)
    val_tokens = rng.integers(0, vocab_size, size=val_len, dtype=np.int64)
    eos = vocab_size - 1
    train_tokens[:: max(64, vocab_size)] = eos
    val_tokens[:: max(64, vocab_size)] = eos
    train_meta = write_shard(
        os.path.join(out_dir, "train_0000.bin"), train_tokens, dtype_name
    )
    val_meta = write_shard(os.path.join(out_dir, "val.bin"), val_tokens, dtype_name)
    tokenizer_hash = hashlib.sha256(
        f"synthetic:{vocab_size}:{seed}".encode("utf-8")
    ).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": dtype_name,
        "vocab_size": vocab_size,
        "eos_token_id": eos,
        "tokenizer": "synthetic",
        "tokenizer_hash": tokenizer_hash,
        "dataset": "synthetic",
        "dataset_config": "t4_smoke",
        "split": "train",
        "seed": seed,
        "shard_tokens": int(train_len),
        "target_train_tokens": int(train_len),
        "target_val_tokens": int(val_len),
        "train_tokens": int(train_len),
        "val_tokens": int(val_len),
        "shards": [{"path": "train_0000.bin", **train_meta}],
        "val_shard": {"path": "val.bin", **val_meta},
        "status": "complete",
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "synthetic-0",
            "train_tokens": int(train_len),
            "val_tokens": int(val_len),
        },
        "created_at": _now(),
        "updated_at": _now(),
    }
    path = os.path.join(out_dir, "manifest.json")
    atomic_write_json(path, manifest)
    return path


def _resolve_inner(args, variant: str, vocab_size: int) -> int:
    override = (
        args.expert_inner_dim_gqa if variant == "gqa_moe" else args.expert_inner_dim_mla
    )
    if override and override > 0:
        return int(override)
    row = match_inner_dim(
        target_params=args.target_params,
        vocab_size=vocab_size,
        model_type="moe",
        variant=("gqa" if variant == "gqa_moe" else "mla"),
        preset=PRIMARY_PAIR,
        emb_dim=args.emb_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        context_length=args.context_length,
    )
    return int(row["expert_inner_dim"])


def _build_cfg(args, variant: str, vocab_size: int) -> GPTConfig:
    inner = _resolve_inner(args, variant, vocab_size)
    if variant == "gqa_moe":
        attn = attention_kwargs(PRIMARY_PAIR, "gqa")
        cfg = GPTConfig(
            vocab_size=vocab_size,
            context_length=args.context_length,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            n_kv_heads=attn["n_kv_heads"],
            n_layers=args.n_layers,
            drop_rate=0.0,
            norm_type="rmsnorm",
            qkv_bias=False,
            pos_encoding="rope",
            attn_impl="gqa",
            attn_kernel=args.attn_kernel,
            n_experts=args.n_experts,
            top_k=args.top_k,
            aux_loss_coef=args.aux_loss_coef,
            expert_inner_dim=inner,
            moe_dispatch="sorted",
            expert_stats=True,
        )
    else:
        attn = attention_kwargs(PRIMARY_PAIR, "mla")
        cfg = GPTConfig(
            vocab_size=vocab_size,
            context_length=args.context_length,
            emb_dim=args.emb_dim,
            n_heads=args.n_heads,
            n_kv_heads=None,
            n_layers=args.n_layers,
            drop_rate=0.0,
            norm_type="rmsnorm",
            qkv_bias=False,
            pos_encoding="rope",
            attn_impl="mla",
            attn_kernel=args.attn_kernel,
            kv_lora_rank=args.kv_lora_rank,
            qk_rope_head_dim=args.qk_rope_head_dim,
            n_experts=args.n_experts,
            top_k=args.top_k,
            aux_loss_coef=args.aux_loss_coef,
            expert_inner_dim=inner,
            moe_dispatch="sorted",
            expert_stats=True,
        )
    return cfg


def _last_eval(metrics_path: str):
    try:
        rows = [r for r in read_jsonl(metrics_path) if r.get("type") == "eval"]
        return rows[-1] if rows else None
    except Exception:
        return None


def _run_variant(
    variant: str,
    args,
    manifest_obj: ShardManifest,
    grad_accum: int,
    vocab_size: int,
    run_root: str,
) -> dict:
    cfg = _build_cfg(args, variant, vocab_size)
    run_dir = os.path.join(run_root, variant)
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    summary_path = os.path.join(run_dir, "summary.json")
    split_step = max(1, args.steps // 2) if args.steps > 1 else args.steps
    common = dict(
        steps=args.steps,
        micro_batch=args.micro_batch,
        grad_accum=grad_accum,
        lr=args.lr,
        lr_min_frac=args.lr_min_frac,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        beta1=0.9,
        beta2=0.95,
        grad_clip=1.0,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        seed=args.seed,
        device=torch.device(args.device),
        log_every=args.log_every,
        show_progress=True,
        precision=args.precision,
        run_dir=run_dir,
        keep_last=args.keep_last,
        keep_best=1,
        save_every_min=args.save_every_min,
        metrics_jsonl=metrics_path,
        summary_json=summary_path,
        manifest_hash=manifest_obj.manifest_hash,
        tokenizer_hash=manifest_obj.data.get("tokenizer_hash"),
        dataset_desc="synthetic:t4_smoke"
        if manifest_obj.data.get("dataset") == "synthetic"
        else f"{manifest_obj.data.get('dataset')}:{manifest_obj.data.get('dataset_config')}",
        tokenizer_desc=str(manifest_obj.data.get("tokenizer", "hf")),
        save_at_end=True,
    )

    resume_cycle_ok = True
    first_checkpoint = None
    if split_step < args.steps:
        loader1 = ShardedBatchLoader(
            manifest_obj,
            context_length=args.context_length,
            micro_batch=args.micro_batch,
            grad_accum=grad_accum,
            seed=args.seed,
            verify=False,
        )
        print(f"[t4_smoke] {variant}: first half {split_step}/{args.steps} fp16/AMP steps")
        metrics_first, _ = train_model(
            cfg,
            data_loader=loader1,
            stop_step=split_step,
            resume="none",
            **common,
        )
        from src import checkpoint as ckpt_ops

        first_checkpoint = ckpt_ops.find_latest(run_dir)
        loader2 = ShardedBatchLoader(
            manifest_obj,
            context_length=args.context_length,
            micro_batch=args.micro_batch,
            grad_accum=grad_accum,
            seed=args.seed,
            verify=False,
        )
        print(f"[t4_smoke] {variant}: resume cycle from {first_checkpoint}")
        metrics, _ = train_model(
            cfg,
            data_loader=loader2,
            stop_step=None,
            resume="auto",
            **common,
        )
        resume_cycle_ok = (
            first_checkpoint is not None
            and metrics["tokens_seen"]
            == args.steps * args.micro_batch * grad_accum * args.context_length
        )
        tokens_per_s = metrics["tokens_per_s"]
        overflow_count = metrics["overflow_count"]
    else:
        loader = ShardedBatchLoader(
            manifest_obj,
            context_length=args.context_length,
            micro_batch=args.micro_batch,
            grad_accum=grad_accum,
            seed=args.seed,
            verify=False,
        )
        metrics, _ = train_model(
            cfg, data_loader=loader, stop_step=None, resume="none", **common
        )
        tokens_per_s = metrics["tokens_per_s"]
        overflow_count = metrics["overflow_count"]

    latest = _last_eval(metrics_path) or {}
    result = {
        "variant": variant,
        "config": {
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "emb_dim": cfg.emb_dim,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
            "attn_impl": cfg.attn_impl,
            "expert_inner_dim": cfg.expert_inner_dim,
            "n_experts": cfg.n_experts,
            "top_k": cfg.top_k,
        },
        "steps": args.steps,
        "split_step": split_step,
        "tokens_seen": metrics["tokens_seen"],
        "tokens_per_s": tokens_per_s,
        "final_val_loss": metrics["final_val_loss"],
        "train_loss_last": latest.get("train_loss"),
        "grad_norm": latest.get("grad_norm"),
        "peak_memory_allocated_bytes": latest.get("peak_memory_allocated_bytes"),
        "peak_memory_reserved_bytes": latest.get("peak_memory_reserved_bytes"),
        "attn_backends": metrics.get("attn_backends"),
        "overflow_count": overflow_count,
        "overflow_happened": bool(overflow_count > 0),
        "resume_cycle_ok": resume_cycle_ok,
        "first_checkpoint": first_checkpoint,
        "run_dir": run_dir,
    }
    print(
        f"[t4_smoke] {variant}: val_loss={result['final_val_loss']:.4f} "
        f"grad_norm={result['grad_norm']} tokens/s={result['tokens_per_s']:,.1f} "
        f"peak_alloc={result['peak_memory_allocated_bytes']} "
        f"backends={result['attn_backends']} "
        f"overflow={result['overflow_happened']} ({overflow_count}) "
        f"resume_ok={resume_cycle_ok}"
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--global-batch-tokens", type=int, default=131072)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=21)
    parser.add_argument("--target-params", type=int, default=133_700_000)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--kv-lora-rank", type=int, default=224)
    parser.add_argument("--qk-rope-head-dim", type=int, default=32)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--expert-inner-dim-gqa", type=int, default=0)
    parser.add_argument("--expert-inner-dim-mla", type=int, default=0)
    parser.add_argument("--attn-kernel", choices=["sdpa", "manual"], default="sdpa")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min-frac", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--save-every-min", type=float, default=0.0)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--data-manifest", default=None)
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.precision == "fp16" and device.type != "cuda":
        raise SystemExit("--precision fp16 requires --device cuda; use --precision fp32 on CPU")
    if not torch.cuda.is_available() and device.type == "cuda":
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    grad_accum = derive_grad_accum(
        args.micro_batch, args.grad_accum, args.global_batch_tokens, args.context_length
    )
    out_root = args.out_dir or os.path.join(
        "results", "t4_smoke_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(out_root, exist_ok=True)
    if args.data_manifest:
        manifest_path = args.data_manifest
        manifest_obj = ShardManifest.from_file(manifest_path)
        vocab_size = manifest_obj.vocab_size
    else:
        vocab_size = args.vocab_size
        manifest_path = make_synthetic_manifest(
            os.path.join(out_root, "synthetic_data"),
            vocab_size=vocab_size,
            steps=args.steps,
            micro_batch=args.micro_batch,
            grad_accum=grad_accum,
            context_length=args.context_length,
            eval_batches=args.eval_batches,
            seed=args.seed,
        )
        manifest_obj = ShardManifest.from_file(manifest_path)

    results = []
    for variant in ("gqa_moe", "mla_moe"):
        results.append(
            _run_variant(
                variant, args, manifest_obj, grad_accum, vocab_size, out_root
            )
        )
    payload = {
        "args": vars(args),
        "vocab_size": vocab_size,
        "grad_accum_derived": grad_accum,
        "rows": results,
        "versions": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,
        },
        "timestamp": _now(),
    }
    out_path = os.path.join(out_root, "t4_smoke_results.json")
    atomic_write_json(out_path, payload)
    print(f"[t4_smoke] results -> {out_path}")
    return payload


if __name__ == "__main__":
    main()