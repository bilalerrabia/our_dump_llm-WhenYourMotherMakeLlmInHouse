"""Training step throughput benchmark and wall-clock projection (item 21).

Examples (T4):
    python -m src.bench_train --data-manifest /content/data/manifest.json \\
        --variants dense_gqa,moe_gqa,moe_mla --device cuda --precision fp16 \\
        --out results/time_budget.json
CPU smoke:
    python -m src.bench_train --device cpu --precision fp32 --variants dense_gqa \\
        --steps 2 --warmup 1 --context-length 8 --micro-batch 2 --grad-accum 1 \\
        --global-batch-tokens 0 --vocab-size 64 --emb-dim 32 --n-heads 4 \\
        --n-layers 1 --expert-inner-dim 32 --out /tmp/bench.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_format import atomic_write_json
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel, active_param_count, param_count
from src.LLM_arch.presets import (
    MHA_REFERENCE,
    PRIMARY_PAIR,
    attention_kwargs,
)
from src.match_configs import DEFAULT_TARGET, DEFAULT_VOCAB_SIZE, match_inner_dim
from src.sharded_data import ShardedBatchLoader, ShardManifest
from src.train import derive_grad_accum


def project_hours(
    tokens: float,
    tokens_per_s: float,
    eval_frac: float = 0.05,
    restart_buffer: float = 1.2,
) -> float:
    """Projected hours including eval overhead and restart buffer."""
    if tokens_per_s is None or tokens_per_s <= 0:
        raise ValueError("tokens_per_s must be > 0")
    return (
        float(tokens)
        / float(tokens_per_s)
        / 3600.0
        * (1.0 + float(eval_frac))
        * float(restart_buffer)
    )


class SyntheticStepSource:
    """Random-token micro-batch source for speed-only benchmarks."""

    def __init__(
        self,
        micro_batch: int,
        grad_accum: int,
        context_length: int,
        vocab_size: int,
        seed: int = 123,
    ):
        self.micro_batch = int(micro_batch)
        self.grad_accum = int(grad_accum)
        self.context_length = int(context_length)
        self.vocab_size = int(vocab_size)
        self.generator = torch.Generator().manual_seed(seed)

    def next_optimizer_step(self):
        batches = []
        for _ in range(self.grad_accum):
            x = torch.randint(
                0,
                self.vocab_size,
                (self.micro_batch, self.context_length),
                generator=self.generator,
            )
            y = torch.randint(
                0,
                self.vocab_size,
                (self.micro_batch, self.context_length),
                generator=self.generator,
            )
            batches.append((x, y))
        return batches


def measure_step_time(model: GPTModel, loader, args, steps: int = 50, warmup: int = 20) -> dict:
    """Measure wall time per optimizer step (fwd+bwd+optimizer, sync, no eval)."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if warmup < 0:
        warmup = 0
    device = torch.device(getattr(args, "device", "cpu"))
    precision = getattr(args, "precision", "fp16")
    if precision not in {"fp32", "fp16"}:
        raise ValueError(f"unknown precision {precision!r}")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("fp16 benchmark requires --device cuda")
    micro_batch = int(getattr(args, "micro_batch", 8))
    grad_accum = int(getattr(args, "grad_accum", 32))
    context_length = int(getattr(args, "context_length", model.cfg.context_length))
    lr = float(getattr(args, "lr", 3e-4))
    step_tokens = micro_batch * grad_accum * context_length

    model = model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if precision == "fp16" else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if precision == "fp16"
        else __import__("contextlib").nullcontext()
    )
    total_iters = warmup + steps
    started = None
    for i in range(total_iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i == warmup:
            started = time.perf_counter()
        micro_batches = loader.next_optimizer_step()
        optimizer.zero_grad(set_to_none=True)
        n_micro = len(micro_batches)
        if n_micro < 1:
            raise ValueError("loader returned no micro-batches")
        for inputs, targets in micro_batches:
            inputs = inputs.to(device)
            targets = targets.to(device)
            with autocast:
                logits = model(inputs)
                ce = F.cross_entropy(
                    logits.float().view(-1, model.cfg.vocab_size),
                    targets.view(-1),
                )
                aux = model.last_aux_loss
                loss = ce if aux is None else ce + model.cfg.aux_loss_coef * aux.float()
            loss = loss / n_micro
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_alloc = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    peak_reserved = int(torch.cuda.max_memory_reserved()) if device.type == "cuda" else 0
    return {
        "steps": int(steps),
        "warmup": int(warmup),
        "step_time_s": elapsed / steps,
        "tokens_per_step": int(step_tokens),
        "tokens_per_s": step_tokens * steps / max(elapsed, 1e-9),
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "context_length": context_length,
        "precision": precision,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else None,
        "peak_memory_allocated_bytes": peak_alloc,
        "peak_memory_reserved_bytes": peak_reserved,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def resolve_variant_config(variant: str, args: argparse.Namespace, vocab_size: int) -> GPTConfig:
    if "_" not in variant:
        raise ValueError(f"unknown variant {variant!r}")
    model_type, attn = variant.split("_", 1)
    if model_type not in {"dense", "moe"}:
        raise ValueError(f"unknown model type in variant {variant!r}")
    if attn not in {"mha", "gqa", "mla"}:
        raise ValueError(f"unknown attention in variant {variant!r}")
    if attn == "mha":
        preset = MHA_REFERENCE
        attn_kw = {"attn_impl": "mha", "n_kv_heads": None}
    else:
        preset = PRIMARY_PAIR
        attn_kw = attention_kwargs(preset, attn)
    inner = int(getattr(args, "expert_inner_dim", 0) or 0)
    if inner <= 0:
        inner = None
        matching_json = getattr(args, "matching_json", None)
        if matching_json and os.path.isfile(matching_json):
            try:
                payload = json.load(open(matching_json, encoding="utf-8"))
                for row in payload.get("rows", []):
                    if (
                        row.get("model_type") == model_type
                        and row.get("variant") == attn
                        and row.get("preset") == preset
                    ):
                        inner = int(row["expert_inner_dim"])
                        break
            except Exception:
                inner = None
        if inner is None:
            row = match_inner_dim(
                target_params=int(getattr(args, "target_params", DEFAULT_TARGET)),
                vocab_size=vocab_size,
                model_type=model_type,
                variant=attn,
                preset=preset,
                emb_dim=args.emb_dim,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                context_length=args.context_length,
            )
            inner = int(row["expert_inner_dim"])
    return GPTConfig(
        vocab_size=vocab_size,
        context_length=args.context_length,
        emb_dim=args.emb_dim,
        n_heads=args.n_heads,
        n_kv_heads=attn_kw.get("n_kv_heads"),
        n_layers=args.n_layers,
        drop_rate=0.0,
        norm_type="rmsnorm",
        qkv_bias=False,
        pos_encoding="rope",
        attn_impl=attn_kw["attn_impl"],
        attn_kernel=getattr(args, "attn_kernel", "sdpa"),
        kv_lora_rank=attn_kw.get("kv_lora_rank"),
        qk_rope_head_dim=attn_kw.get("qk_rope_head_dim"),
        mla_kv_norm=False,
        n_experts=4 if model_type == "moe" else 1,
        top_k=2 if model_type == "moe" else 1,
        aux_loss_coef=0.01,
        expert_inner_dim=inner,
        moe_dispatch="sorted",
        expert_stats=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="dense_gqa,moe_gqa,moe_mla")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--micro-batch", "--batch-size", dest="micro_batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--global-batch-tokens", type=int, default=131072)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--data-manifest", default=None)
    parser.add_argument("--matching-json", default="results/matching.json")
    parser.add_argument("--out", default="results/time_budget.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=21)
    parser.add_argument("--expert-inner-dim", type=int, default=0)
    parser.add_argument("--attn-kernel", choices=["sdpa", "manual"], default="sdpa")
    parser.add_argument("--target-params", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--eval-frac", type=float, default=0.05)
    parser.add_argument("--restart-buffer", type=float, default=1.2)
    parser.add_argument("--project-tokens", default="1300000000,2600000000")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.precision == "fp16" and device.type != "cuda":
        raise SystemExit("--precision fp16 requires --device cuda; use --precision fp32 on CPU")
    grad_accum = derive_grad_accum(
        args.micro_batch, args.grad_accum, args.global_batch_tokens, args.context_length
    )
    args.grad_accum = grad_accum
    manifest = None
    if args.data_manifest:
        manifest = ShardManifest.from_file(args.data_manifest)
        vocab_size = manifest.vocab_size
    else:
        vocab_size = args.vocab_size
    project_tokens = [int(x) for x in args.project_tokens.split(",") if x.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    rows = []
    for variant in variants:
        cfg = resolve_variant_config(variant, args, vocab_size)
        model = GPTModel(cfg)
        if manifest is not None:
            loader = ShardedBatchLoader(
                manifest,
                context_length=args.context_length,
                micro_batch=args.micro_batch,
                grad_accum=grad_accum,
                seed=args.seed,
                verify=False,
            )
        else:
            loader = SyntheticStepSource(
                args.micro_batch,
                grad_accum,
                args.context_length,
                vocab_size,
                seed=args.seed,
            )
        result = measure_step_time(model, loader, args, steps=args.steps, warmup=args.warmup)
        result.update(
            {
                "variant": variant,
                "model_type": variant.split("_", 1)[0],
                "attn_impl": variant.split("_", 1)[1],
                "total_params": param_count(model),
                "active_params": active_param_count(model),
                "config": cfg.to_dict(),
                "projected_hours": {
                    str(tokens): project_hours(
                        tokens, result["tokens_per_s"], args.eval_frac, args.restart_buffer
                    )
                    for tokens in project_tokens
                },
            }
        )
        rows.append(result)
        print(
            f"[bench_train] {variant}: {result['step_time_s']:.4f}s/step, "
            f"{result['tokens_per_s']:,.1f} tok/s, "
            f"peak {result['peak_memory_allocated_bytes']:,} B"
        )
    payload = {
        "rows": rows,
        "variants": variants,
        "eval_frac": args.eval_frac,
        "restart_buffer": args.restart_buffer,
        "project_tokens": project_tokens,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    atomic_write_json(args.out, payload)
    print(f"[bench_train] json -> {args.out}")
    return payload


if __name__ == "__main__":
    main()