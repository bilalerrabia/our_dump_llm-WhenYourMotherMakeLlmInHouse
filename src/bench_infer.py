"""Inference benchmark: prefill/decode speed, peak memory, measured cache bytes.

Random tokens only (speed and memory, no quality claims). The cache is a real
``KVCache`` (post-RoPE K/V at n_kv heads for MHA/GQA; c_kv + shared k_pe for
MLA); MLA can run naive or absorbed decoding. ``--preset/--variant`` or a
comma list ``--presets preset:variant,...`` select the matched configs. OOM is
caught per row and recorded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.LLM_arch.cache import KVCache, resolve_dtype
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel
from src.LLM_arch.presets import MHA_REFERENCE, attention_kwargs


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_int_list(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def _read_json(path: str | None) -> dict | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _matching_row(matching: dict | None, preset: str, variant: str) -> dict | None:
    if not matching:
        return None
    for row in matching.get("rows", []):
        if row.get("preset") == preset and row.get("variant") == variant:
            return row
    return None


def build_model_config(
    args: argparse.Namespace,
    preset: str,
    variant: str,
    *,
    rope_max_len: int,
    matching: dict | None = None,
) -> GPTConfig:
    if preset == "none":
        if variant == "mha":
            attn = {"attn_impl": "mha", "n_kv_heads": None}
        elif variant == "gqa":
            n_kv = args.n_kv_heads if args.n_kv_heads is not None else 2
            attn = {"attn_impl": "gqa", "n_kv_heads": n_kv}
        else:
            attn = {
                "attn_impl": "mla",
                "n_kv_heads": None,
                "kv_lora_rank": args.kv_lora_rank,
                "qk_rope_head_dim": args.qk_rope_head_dim,
            }
    else:
        attn = attention_kwargs(preset, variant)
        if variant == "mla":
            attn = dict(attn)
            if args.kv_lora_rank is not None:
                attn["kv_lora_rank"] = args.kv_lora_rank
            if args.qk_rope_head_dim is not None:
                attn["qk_rope_head_dim"] = args.qk_rope_head_dim
    row = _matching_row(matching, preset, variant)
    inner_dim = args.expert_inner_dim
    if inner_dim is None and row is not None:
        inner_dim = row.get("expert_inner_dim")
    if inner_dim is None:
        inner_dim = args.expert_inner_dim if args.expert_inner_dim is not None else 3120
    n_experts = args.n_experts
    top_k = args.top_k
    if row is not None and row.get("model_type") == "dense":
        n_experts, top_k = 1, 1
    return GPTConfig(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        emb_dim=args.emb_dim,
        n_heads=args.n_heads,
        n_kv_heads=attn.get("n_kv_heads"),
        n_layers=args.n_layers,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl=attn["attn_impl"],
        kv_lora_rank=attn.get("kv_lora_rank"),
        qk_rope_head_dim=attn.get("qk_rope_head_dim"),
        n_experts=n_experts,
        top_k=top_k,
        expert_inner_dim=inner_dim,
        rope_max_len=rope_max_len,
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def _peak(device: torch.device) -> tuple[int, int]:
    if device.type == "cuda":
        return (
            int(torch.cuda.max_memory_allocated()),
            int(torch.cuda.max_memory_reserved()),
        )
    return 0, 0


def _is_oom(exc: BaseException) -> bool:
    oom_types = tuple(
        e
        for e in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
            MemoryError,
        )
        if e is not None
    )
    if isinstance(exc, oom_types):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


@torch.no_grad()
def bench_one(
    model: GPTModel,
    cache: KVCache,
    prompt_len: int,
    decode_tokens: int,
    batch_size: int,
    device: torch.device | str = "cpu",
    *,
    warmup: int = 5,
    absorbed: bool = False,
    seed: int = 123,
    cache_dtype: str | torch.dtype = "fp32",
    model_dtype: str = "fp32",
) -> dict:
    """Time prefill + single-token decode on random ids; return one result row."""
    device = torch.device(device)
    model.eval()
    if batch_size < 1 or prompt_len < 1 or decode_tokens < 0:
        raise ValueError("batch_size/prompt_len must be >= 1, decode_tokens >= 0")
    vocab_size = model.cfg.vocab_size
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(
        0, vocab_size, (batch_size, prompt_len + decode_tokens), generator=generator
    ).to(device)

    def run_once() -> None:
        cache.reset()
        model(ids[:, :prompt_len], position_offset=0, cache=cache, absorbed=absorbed)
        for t in range(decode_tokens):
            pos = prompt_len + t
            model(
                ids[:, pos : pos + 1],
                position_offset=pos,
                cache=cache,
                absorbed=absorbed,
            )

    for _ in range(max(0, int(warmup))):
        run_once()
    _sync(device)
    cache.reset()
    _reset_peak(device)

    start = time.perf_counter()
    model(ids[:, :prompt_len], position_offset=0, cache=cache, absorbed=absorbed)
    _sync(device)
    prefill_s = time.perf_counter() - start
    cache_bytes = int(cache.nbytes())

    start = time.perf_counter()
    for t in range(decode_tokens):
        pos = prompt_len + t
        model(
            ids[:, pos : pos + 1],
            position_offset=pos,
            cache=cache,
            absorbed=absorbed,
        )
    _sync(device)
    decode_s = time.perf_counter() - start
    cache_bytes_total = int(cache.nbytes())
    peak_alloc, peak_reserved = _peak(device)

    per_layer = int(sum(b.att.cache_values_per_token() for b in model.trf_blocks))
    elems_first_layer = int(model.trf_blocks[0].att.cache_values_per_token())
    dtype_obj = resolve_dtype(cache_dtype)
    bytes_per_value = torch.tensor([], dtype=dtype_obj).element_size()
    formula_cache_bytes = (
        per_layer * prompt_len * bytes_per_value * batch_size
    )
    return {
        "context_length": int(prompt_len),
        "batch_size": int(batch_size),
        "decode_tokens": int(decode_tokens),
        "absorbed": bool(absorbed),
        "prefill_s": float(prefill_s),
        "prefill_tok_s": float(prompt_len * batch_size / max(prefill_s, 1e-12)),
        "decode_s": float(decode_s),
        "decode_tok_s": float(decode_tokens * batch_size / max(decode_s, 1e-12)),
        "peak_memory_allocated_bytes": int(peak_alloc),
        "peak_memory_reserved_bytes": int(peak_reserved),
        "cache_bytes": int(cache_bytes),
        "cache_bytes_total": int(cache_bytes_total),
        "cache_bytes_formula": int(formula_cache_bytes),
        "cache_elements_per_token_per_layer": elems_first_layer,
        "cache_values_per_token_all_layers": per_layer,
        "cache_dtype": str(cache_dtype) if isinstance(cache_dtype, str) else str(dtype_obj),
        "model_dtype": str(model_dtype),
        "n_layers": int(model.cfg.n_layers),
        "oom": False,
        "error": None,
        "timestamp": _now(),
    }


def _parse_presets(
    preset: str, variant: str, presets_arg: str | None
) -> list[tuple[str, str]]:
    if presets_arg:
        out = []
        for spec in presets_arg.split(","):
            spec = spec.strip()
            if not spec:
                continue
            if ":" not in spec:
                raise ValueError(
                    f"bad --presets entry {spec!r}; expected preset:variant"
                )
            p, v = spec.split(":", 1)
            attention_kwargs(p, v)
            out.append((p, v))
        return out
    if preset != "none":
        attention_kwargs(preset, variant)
    elif variant not in {"mha", "gqa", "mla"}:
        raise ValueError(f"unknown variant {variant!r}")
    return [(preset, variant)]


def run_benchmark(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    contexts = _parse_int_list(args.contexts)
    batches = _parse_int_list(args.batch_sizes)
    if not contexts or not batches:
        raise ValueError("contexts and batch-sizes must be non-empty")
    if args.decode_tokens < 0:
        raise ValueError("decode-tokens must be >= 0")
    max_context = max(contexts)
    rope_max_len = max(args.rope_max_len, max_context + args.decode_tokens)
    matching = _read_json(args.matching_json)
    pairs = _parse_presets(args.preset, args.variant, args.presets)
    dtype_choice = args.dtype
    cache_dtype_choice = resolve_dtype(args.cache_dtype)

    rows: list[dict] = []
    for preset, variant in pairs:
        torch.manual_seed(args.seed)
        cfg = build_model_config(
            args, preset, variant, rope_max_len=rope_max_len, matching=matching
        )
        model = GPTModel(cfg).to(device)
        if args.checkpoint:
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            model_state = state.get("model", state)
            model.load_state_dict(model_state)
        if dtype_choice == "fp16":
            model = model.half()
        model.eval()

        modes = [False]
        if cfg.attn_impl == "mla":
            if args.mla_decode_mode == "naive":
                modes = [False]
            elif args.mla_decode_mode == "absorbed":
                modes = [True]
            else:
                modes = [False, True]

        for absorbed in modes:
            for context in contexts:
                for batch in batches:
                    row_base = {
                        "preset": preset,
                        "variant": variant,
                        "absorbed": bool(absorbed),
                        "context_length": int(context),
                        "batch_size": int(batch),
                        "decode_tokens": int(args.decode_tokens),
                        "dtype": dtype_choice,
                        "cache_dtype": args.cache_dtype,
                        "device": str(device),
                        "gpu_name": (
                            torch.cuda.get_device_name(0)
                            if device.type == "cuda"
                            else None
                        ),
                        "torch_version": torch.__version__,
                    }
                    try:
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        cache = KVCache(
                            cfg,
                            batch,
                            context + args.decode_tokens,
                            dtype=cache_dtype_choice,
                            device=device,
                        )
                        row = bench_one(
                            model,
                            cache,
                            context,
                            args.decode_tokens,
                            batch,
                            device,
                            warmup=args.warmup,
                            absorbed=absorbed,
                            seed=args.seed,
                            cache_dtype=args.cache_dtype,
                            model_dtype=dtype_choice,
                        )
                        row.update(row_base)
                        row["mla_decode_mode"] = (
                            "absorbed" if absorbed else "naive"
                        ) if cfg.attn_impl == "mla" else None
                        rows.append(row)
                    except Exception as exc:
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        if not _is_oom(exc):
                            raise
                        row = dict(row_base)
                        row.update(
                            {
                                "oom": True,
                                "error": str(exc),
                                "prefill_s": None,
                                "prefill_tok_s": None,
                                "decode_s": None,
                                "decode_tok_s": None,
                                "peak_memory_allocated_bytes": None,
                                "peak_memory_reserved_bytes": None,
                                "cache_bytes": None,
                                "cache_bytes_total": None,
                                "cache_bytes_formula": None,
                                "cache_elements_per_token_per_layer": int(
                                    model.trf_blocks[0].att.cache_values_per_token()
                                ),
                                "absorbed": bool(absorbed),
                                "timestamp": _now(),
                            }
                        )
                        rows.append(row)
                    if args.verbose:
                        print(
                            f"{preset}/{variant} ctx={context} batch={batch} "
                            f"absorbed={absorbed} oom={rows[-1]['oom']} "
                            f"prefill={rows[-1].get('prefill_tok_s')} "
                            f"decode={rows[-1].get('decode_tok_s')}"
                        )

    payload = {
        "created_at": _now(),
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else None
        ),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "seed": int(args.seed),
        "contexts": contexts,
        "batch_sizes": batches,
        "decode_tokens": int(args.decode_tokens),
        "dtype": dtype_choice,
        "cache_dtype": args.cache_dtype,
        "rope_max_len": int(rope_max_len),
        "mla_decode_mode": args.mla_decode_mode,
        "rows": rows,
    }
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        default="none",
        choices=["none", MHA_REFERENCE, "gqa1_mla96", "gqa2_mla224", "gqa3_mla352", "gqa6_mla736"],
    )
    parser.add_argument("--variant", default="gqa", choices=["mha", "gqa", "mla"])
    parser.add_argument(
        "--presets",
        default=None,
        help="comma list preset:variant (overrides --preset/--variant)",
    )
    parser.add_argument("--matching-json", default="results/matching.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--contexts", default="512,1024,2048,4096,8192")
    parser.add_argument("--max-seq-len", dest="rope_max_len", type=int, default=8192)
    parser.add_argument("--rope-max-len", dest="rope_max_len", type=int, default=8192)
    parser.add_argument("--batch-sizes", default="1,8")
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--dtype", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--cache-dtype", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument(
        "--mla-decode-mode",
        choices=["naive", "absorbed", "both"],
        default="both",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", default="results/infer_bench.json")
    parser.add_argument("--verbose", action="store_true")
    # Model/dimension overrides (defaults match the 133.7M config; tiny CPU runs
    # override these).
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=21)
    parser.add_argument("--n-kv-heads", type=int, default=None)
    parser.add_argument("--kv-lora-rank", type=int, default=None)
    parser.add_argument("--qk-rope-head-dim", type=int, default=None)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--expert-inner-dim", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.dtype == "fp16" and args.device == "cpu":
        # fp16 matmuls on CPU are unsupported/slow; tiny tests pass fp32.
        raise SystemExit("--dtype fp16 needs --device cuda; pass --dtype fp32 on CPU")
    payload = run_benchmark(args)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = f"{args.out}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, args.out)
    print(f"wrote {args.out} ({len(payload['rows'])} rows)")
    return payload


if __name__ == "__main__":
    main()