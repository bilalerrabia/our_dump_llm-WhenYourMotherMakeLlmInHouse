"""Match expert_inner_dim to a target parameter count using real GPTModel objects.

The search runs on the meta device (real module shapes, no weight allocation)
and covers dense and MoE (4 experts, top-2) models for MHA, GQA and MLA over the
cache-matched presets in ``src.LLM_arch.presets``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel, active_param_count, param_count
from src.LLM_arch.presets import (
    CACHE_PAIRS,
    MHA_REFERENCE,
    ROPE_HEAD_DIM,
    attention_kwargs,
)

DEFAULT_TARGET = 133_700_000
DEFAULT_VOCAB_SIZE = 8192  # total vocab including one EOS token (id 8191)
DEFAULT_INNER_STEP = 8
DEFAULT_INNER_MIN = 64
DEFAULT_INNER_MAX = 8192


def build_config(
    *,
    vocab_size: int,
    model_type: str,
    variant: str,
    preset: str,
    expert_inner_dim: int,
    emb_dim: int = 768,
    n_heads: int = 12,
    n_layers: int = 21,
    context_length: int = 512,
    n_experts: int = 4,
    top_k: int = 2,
    rope_base: float = 10_000.0,
    aux_loss_coef: float = 0.01,
) -> GPTConfig:
    """Build a GPTConfig for one matching row."""
    if model_type == "dense":
        n_experts, top_k = 1, 1
    elif model_type != "moe":
        raise ValueError(f"unknown model_type: {model_type!r}")
    attn = attention_kwargs(preset, variant)
    return GPTConfig(
        vocab_size=vocab_size,
        context_length=context_length,
        emb_dim=emb_dim,
        n_heads=n_heads,
        n_kv_heads=attn.get("n_kv_heads"),
        n_layers=n_layers,
        drop_rate=0.0,
        norm_type="rmsnorm",
        qkv_bias=False,
        pos_encoding="rope",
        rope_base=rope_base,
        attn_impl=attn["attn_impl"],
        kv_lora_rank=attn.get("kv_lora_rank"),
        qk_rope_head_dim=attn.get("qk_rope_head_dim"),
        mla_kv_norm=False,
        n_experts=n_experts,
        top_k=top_k,
        aux_loss_coef=aux_loss_coef,
        expert_inner_dim=expert_inner_dim,
    )


def _model_for(cfg: GPTConfig, device: str = "meta") -> GPTModel:
    with torch.device(device):
        return GPTModel(cfg)


def match_inner_dim(
    *,
    target_params: int = DEFAULT_TARGET,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    model_type: str = "dense",
    variant: str = "gqa",
    preset: str = "gqa2_mla224",
    inner_step: int = DEFAULT_INNER_STEP,
    inner_min: int = DEFAULT_INNER_MIN,
    inner_max: int = DEFAULT_INNER_MAX,
    **config_kwargs,
) -> dict:
    """Search expert_inner_dim (step ``inner_step``) nearest to target_params."""
    if inner_step < 1:
        raise ValueError("inner_step must be >= 1")
    candidates = list(range(inner_min, inner_max + 1, inner_step))
    if not candidates:
        raise ValueError("empty inner_dim search range")

    cache: dict[int, int] = {}

    def total_for(inner: int) -> int:
        if inner not in cache:
            cfg = build_config(
                vocab_size=vocab_size,
                model_type=model_type,
                variant=variant,
                preset=preset,
                expert_inner_dim=inner,
                **config_kwargs,
            )
            cache[inner] = param_count(_model_for(cfg))
        return cache[inner]

    lo, hi = 0, len(candidates) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        total = total_for(candidates[mid])
        if total < target_params:
            lo = mid + 1
        elif total > target_params:
            hi = mid - 1
        else:
            lo = hi = mid
            break

    candidate_indices = sorted(
        {max(0, min(len(candidates) - 1, i)) for i in (lo - 1, lo, hi, hi + 1)}
    )
    best_inner = min(candidate_indices, key=lambda i: abs(total_for(candidates[i]) - target_params))
    inner = candidates[best_inner]
    cfg = build_config(
        vocab_size=vocab_size,
        model_type=model_type,
        variant=variant,
        preset=preset,
        expert_inner_dim=inner,
        **config_kwargs,
    )
    model = _model_for(cfg)
    total = param_count(model)
    active = active_param_count(model)
    cache_elems = model.trf_blocks[0].att.cache_values_per_token()
    diff = total - target_params
    diff_pct = 100.0 * diff / target_params
    return {
        "model_type": model_type,
        "variant": variant,
        "preset": preset,
        "n_kv_heads": cfg.n_kv_heads,
        "kv_lora_rank": cfg.kv_lora_rank if variant == "mla" else None,
        "qk_rope_head_dim": cfg.qk_rope_head_dim if variant == "mla" else None,
        "expert_inner_dim": inner,
        "total_params": total,
        "active_params": active,
        "flops_per_token_6x_active": 6 * active,
        "cache_elements_per_token_per_layer": cache_elems,
        "diff_params": diff,
        "diff_pct": round(diff_pct, 4),
        "within_0_5_pct": abs(diff) <= 0.005 * target_params,
    }


def matching_rows(
    *,
    target_params: int = DEFAULT_TARGET,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    inner_step: int = DEFAULT_INNER_STEP,
    inner_min: int = DEFAULT_INNER_MIN,
    inner_max: int = DEFAULT_INNER_MAX,
    model_types: tuple[str, ...] = ("dense", "moe"),
    **config_kwargs,
) -> list[dict]:
    rows: list[dict] = []
    for model_type in model_types:
        rows.append(
            match_inner_dim(
                target_params=target_params,
                vocab_size=vocab_size,
                model_type=model_type,
                variant="mha",
                preset=MHA_REFERENCE,
                inner_step=inner_step,
                inner_min=inner_min,
                inner_max=inner_max,
                **config_kwargs,
            )
        )
        for name, pair in CACHE_PAIRS.items():
            rows.append(
                match_inner_dim(
                    target_params=target_params,
                    vocab_size=vocab_size,
                    model_type=model_type,
                    variant="gqa",
                    preset=name,
                    inner_step=inner_step,
                    inner_min=inner_min,
                    inner_max=inner_max,
                    **config_kwargs,
                )
            )
        for name, pair in CACHE_PAIRS.items():
            rows.append(
                match_inner_dim(
                    target_params=target_params,
                    vocab_size=vocab_size,
                    model_type=model_type,
                    variant="mla",
                    preset=name,
                    inner_step=inner_step,
                    inner_min=inner_min,
                    inner_max=inner_max,
                    **config_kwargs,
                )
            )
    return rows


def render_markdown(payload: dict) -> str:
    status = payload["status"]
    lines = [
        f"# {status} parameter matching table",
        "",
    ]
    if payload.get("provisional"):
        lines += [
            f"> **PROVISIONAL** — vocabulary size {payload['vocab_size']} "
            "is not the final vocab; rerun once the tokenizer is final.",
            "",
        ]
    lines += [
        f"- target params: {payload['target_params']:,}",
        f"- vocab size: {payload['vocab_size']}",
        f"- inner_dim step: {payload['inner_step']} (range {payload['inner_min']}..{payload['inner_max']})",
        f"- max allowed diff: {payload['max_diff_pct']}%",
        f"- all rows within tolerance: {payload['all_within_tolerance']}",
        "",
        "| model | variant | preset | n_kv | kv_rank | rope | inner | total | active | 6x active FLOPs | cache/tok/layer | diff | diff % | within 0.5% |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        lines.append(
            "| {model_type} | {variant} | {preset} | {n_kv_heads} | {kv_lora_rank} | "
            "{qk_rope_head_dim} | {expert_inner_dim} | {total_params:,} | "
            "{active_params:,} | {flops_per_token_6x_active:,} | "
            "{cache_elements_per_token_per_layer} | {diff_params:+,} | {diff_pct:+.4f} | "
            "{within_0_5_pct} |".format(
                **{
                    **row,
                    "n_kv_heads": "--" if row["n_kv_heads"] is None else row["n_kv_heads"],
                    "kv_lora_rank": "--" if row["kv_lora_rank"] is None else row["kv_lora_rank"],
                    "qk_rope_head_dim": "--"
                    if row["qk_rope_head_dim"] is None
                    else row["qk_rope_head_dim"],
                }
            )
        )
    return "\n".join(lines) + "\n"


def _latex_escape(text) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def render_latex(payload: dict) -> str:
    """Booktabs LaTeX table for the parameter matching rows."""
    lines = [
        f"% vocab size used: {payload['vocab_size']}",
        f"% status: {payload['status']} | target params: {payload['target_params']:,}"
        f" | inner_dim step: {payload['inner_step']}",
        "\\begin{table}[ht]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l r r r r r r}",
        "\\toprule",
        "attention & n\\_kv/rank & d\\_r & inner dim & total params & "
        "active params & KV cache elements/token/layer \\\\",
        "\\midrule",
    ]
    for row in payload["rows"]:
        variant = row.get("variant", "")
        model = row.get("model_type")
        attention = f"{model} {variant}" if model else str(variant)
        if variant == "mla":
            n_kv_rank = row.get("kv_lora_rank")
            d_r = row.get("qk_rope_head_dim")
        else:
            n_kv_rank = row.get("n_kv_heads")
            d_r = None
        lines.append(
            " & ".join(
                [
                    _latex_escape(attention),
                    "--" if n_kv_rank is None else str(int(n_kv_rank)),
                    "--" if d_r is None else str(int(d_r)),
                    str(int(row["expert_inner_dim"])),
                    str(int(row["total_params"])),
                    str(int(row["active_params"])),
                    str(int(row["cache_elements_per_token_per_layer"])),
                ]
            )
            + " \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Parameter-matched attention variants (vocab size "
        f"{_latex_escape(str(payload['vocab_size']))}; n\\_kv/rank and d\\_r are "
        "the KV heads and decoupled RoPE dims, cache elements per token per layer).",
        "\\label{tab:matching}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-params", type=int, default=DEFAULT_TARGET)
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULT_VOCAB_SIZE,
        help="total vocabulary size including EOS (default 8192; use --provisional for other values)",
    )
    parser.add_argument("--inner-step", type=int, default=DEFAULT_INNER_STEP)
    parser.add_argument("--inner-min", type=int, default=DEFAULT_INNER_MIN)
    parser.add_argument("--inner-max", type=int, default=DEFAULT_INNER_MAX)
    parser.add_argument("--max-diff-pct", type=float, default=0.5)
    parser.add_argument(
        "--models",
        default="dense,moe",
        help="comma-separated subset of dense,moe",
    )
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=21)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="mark outputs PROVISIONAL (use with undecided vocab size)",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--out-tex", default=None)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.vocab_size != DEFAULT_VOCAB_SIZE and not args.provisional:
        raise SystemExit(
            f"--vocab-size {args.vocab_size} differs from the default "
            f"{DEFAULT_VOCAB_SIZE}; pass --provisional to mark the output"
        )
    model_types = tuple(m.strip() for m in args.models.split(",") if m.strip())
    rows = matching_rows(
        target_params=args.target_params,
        vocab_size=args.vocab_size,
        inner_step=args.inner_step,
        inner_min=args.inner_min,
        inner_max=args.inner_max,
        model_types=model_types,
        emb_dim=args.emb_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        context_length=args.context_length,
    )
    all_within = all(abs(r["diff_pct"]) <= args.max_diff_pct for r in rows)
    status = "PROVISIONAL" if args.provisional else "FINAL"
    payload = {
        "status": status,
        "provisional": bool(args.provisional),
        "vocab_size": args.vocab_size,
        "target_params": args.target_params,
        "max_diff_pct": args.max_diff_pct,
        "inner_step": args.inner_step,
        "inner_min": args.inner_min,
        "inner_max": args.inner_max,
        "emb_dim": args.emb_dim,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "context_length": args.context_length,
        "all_within_tolerance": all_within,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device_for_matching": "meta",
        "rows": rows,
    }
    if args.provisional:
        payload["note"] = (
            f"Vocabulary size {args.vocab_size} is marked provisional; rerun "
            "from the final tokenizer without --provisional when fixed at 8192."
        )

    out = args.out
    if out is None:
        out = os.path.join(
            "results",
            "matching_PROVISIONAL.json" if args.provisional else "matching.json",
        )
    out_md = args.out_md
    if out_md is None:
        out_md = os.path.join(
            "results",
            "matching_PROVISIONAL.md" if args.provisional else "matching.md",
        )
    out_tex = args.out_tex
    if out_tex is None:
        out_tex = os.path.join(
            "results",
            "matching_PROVISIONAL.tex" if args.provisional else "matching.tex",
        )
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_md) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_tex) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(render_markdown(payload))
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(render_latex(payload))

    print(f"[matching] {len(rows)} rows | status={status} | all_within={all_within}")
    print(f"[matching] json -> {out}")
    print(f"[matching] markdown -> {out_md}")
    print(f"[matching] latex -> {out_tex}")
    if args.strict and not all_within:
        raise SystemExit("some rows exceed the allowed parameter difference")
    return payload


if __name__ == "__main__":
    main()
