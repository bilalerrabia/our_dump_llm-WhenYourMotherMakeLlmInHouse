"""LR pilot: three complete MoE-GQA primary-config mini-runs (item 10).

Default: 100M tokens each, full warmup+cosine schedule, peak LRs
{3e-4, 6e-4, 1e-3}, resumable via checkpoints, one JSONL per LR under
--out-dir. Run on Colab T4 with a prepared manifest:
    python scripts/lr_pilot.py --data-manifest /content/data/manifest.json \
        --out-dir /content/drive/MyDrive/our_llm/lr_pilot \
        --device cuda --precision fp16
Re-running the same command resumes incomplete LRs and skips completed ones.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_format import atomic_write_json
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.presets import PRIMARY_PAIR, attention_kwargs
from src.match_configs import DEFAULT_TARGET, match_inner_dim
from src.sharded_data import ShardManifest, ShardedBatchLoader
from src.train import derive_grad_accum, train_model


def _resolve_inner(args, vocab_size: int) -> int:
    if args.expert_inner_dim and args.expert_inner_dim > 0:
        return int(args.expert_inner_dim)
    if args.matching_json and os.path.isfile(args.matching_json):
        try:
            payload = json.load(open(args.matching_json, encoding="utf-8"))
            for row in payload.get("rows", []):
                if (
                    row.get("model_type") == "moe"
                    and row.get("variant") == "gqa"
                    and row.get("preset") == PRIMARY_PAIR
                ):
                    return int(row["expert_inner_dim"])
        except Exception:
            pass
    row = match_inner_dim(
        target_params=args.target_params,
        vocab_size=vocab_size,
        model_type="moe",
        variant="gqa",
        preset=PRIMARY_PAIR,
        emb_dim=args.emb_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        context_length=args.context_length,
    )
    return int(row["expert_inner_dim"])


def _build_cfg(args, vocab_size: int) -> GPTConfig:
    attn = attention_kwargs(PRIMARY_PAIR, "gqa")
    return GPTConfig(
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
        expert_inner_dim=_resolve_inner(args, vocab_size),
        moe_dispatch="sorted",
        expert_stats=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--out-dir", default="results/lr_pilot")
    parser.add_argument("--lrs", default="0.0003,0.0006,0.001")
    parser.add_argument("--total-tokens", type=int, default=100_000_000)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--global-batch-tokens", type=int, default=131072)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=21)
    parser.add_argument("--target-params", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--expert-inner-dim", type=int, default=0)
    parser.add_argument("--matching-json", default="results/matching.json")
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--attn-kernel", choices=["sdpa", "manual"], default="sdpa")
    parser.add_argument("--lr-min-frac", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-every-min", type=float, default=20.0)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--keep-best", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.precision == "fp16" and device.type != "cuda":
        raise SystemExit("--precision fp16 requires --device cuda; use --precision fp32 on CPU")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    manifest_obj = ShardManifest.from_file(args.data_manifest)
    vocab_size = manifest_obj.vocab_size
    grad_accum = derive_grad_accum(
        args.micro_batch, args.grad_accum, args.global_batch_tokens, args.context_length
    )
    if args.steps is not None:
        steps = int(args.steps)
    else:
        steps = int(
            math.ceil(
                args.total_tokens
                / (args.micro_batch * grad_accum * args.context_length)
            )
        )
    cfg = _build_cfg(args, vocab_size)
    lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for lr in lrs:
        tag = f"{lr:g}"
        run_dir = os.path.join(args.out_dir, f"run_lr_{tag}")
        metrics_jsonl = os.path.join(args.out_dir, f"lr_{tag}.jsonl")
        summary_json = os.path.join(run_dir, "summary.json")
        os.makedirs(run_dir, exist_ok=True)
        summary = None
        if os.path.isfile(summary_json):
            try:
                summary = json.load(open(summary_json, encoding="utf-8"))
            except Exception:
                summary = None
        complete = bool(summary and summary.get("status") == "complete")
        if complete:
            print(
                f"[lr_pilot] lr={tag} already complete "
                f"(val_loss={summary.get('final_val_loss')}, "
                f"tokens={summary.get('tokens_seen')})"
            )
        else:
            loader = ShardedBatchLoader(
                manifest_obj,
                context_length=args.context_length,
                micro_batch=args.micro_batch,
                grad_accum=grad_accum,
                seed=args.seed,
                verify=False,
            )
            print(f"[lr_pilot] lr={tag} start/resume: {steps} steps, {args.total_tokens:,} token target")
            train_model(
                cfg,
                data_loader=loader,
                steps=steps,
                total_tokens=args.total_tokens,
                micro_batch=args.micro_batch,
                grad_accum=grad_accum,
                lr=lr,
                lr_min_frac=args.lr_min_frac,
                warmup_steps=args.warmup_steps,
                weight_decay=args.weight_decay,
                beta1=args.beta1,
                beta2=args.beta2,
                grad_clip=args.grad_clip,
                eval_every=args.eval_every,
                eval_batches=args.eval_batches,
                seed=args.seed,
                device=device,
                log_every=args.log_every,
                precision=args.precision,
                run_dir=run_dir,
                resume="auto",
                save_every_min=args.save_every_min,
                keep_last=args.keep_last,
                keep_best=args.keep_best,
                metrics_jsonl=metrics_jsonl,
                summary_json=summary_json,
                manifest_hash=manifest_obj.manifest_hash,
                tokenizer_hash=manifest_obj.data.get("tokenizer_hash"),
                dataset_desc=(
                    f"{manifest_obj.data.get('dataset')}:"
                    f"{manifest_obj.data.get('dataset_config')}"
                ),
                tokenizer_desc=str(manifest_obj.data.get("tokenizer", "hf")),
                save_at_end=True,
            )
            summary = json.load(open(summary_json, encoding="utf-8"))
        rows.append(
            {
                "lr": lr,
                "tag": tag,
                "run_dir": run_dir,
                "metrics_jsonl": metrics_jsonl,
                "summary_json": summary_json,
                "status": (summary or {}).get("status"),
                "final_val_loss": (summary or {}).get("final_val_loss"),
                "final_val_ppl": (summary or {}).get("final_val_ppl"),
                "tokens_seen": (summary or {}).get("tokens_seen"),
                "checkpoint_path": (summary or {}).get("checkpoint_path"),
            }
        )
        print(
            f"[lr_pilot] lr={tag}: val_loss={(summary or {}).get('final_val_loss')} "
            f"ppl={(summary or {}).get('final_val_ppl')} "
            f"jsonl={metrics_jsonl}"
        )
    payload = {
        "rows": rows,
        "steps": steps,
        "total_tokens": args.total_tokens,
        "grad_accum_derived": grad_accum,
        "config": cfg.to_dict(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    out_path = os.path.join(args.out_dir, "lr_pilot_summary.json")
    atomic_write_json(out_path, payload)
    print(f"[lr_pilot] summary -> {out_path}")
    return payload


if __name__ == "__main__":
    main()