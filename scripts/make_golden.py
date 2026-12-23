"""Regenerate fp32 golden logits/weights for tiny fixed-seed model variants.

Writes tests/golden/input.npy, tests/golden/configs.json, and for each variant
tests/golden/<variant>.npy (fp32 logits) + <variant>_weights.npz (state_dict).
Run only when the forward pass intentionally changes; otherwise tests/test_golden.py
must keep matching.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel

OUT_DIR = os.path.join(ROOT, "tests", "golden")
MODEL_SEED = 20260101
INPUT_SEED = 99
VARIANTS = [
    ("dense_mha", "mha", "dense"),
    ("dense_gqa", "gqa", "dense"),
    ("dense_mla", "mla", "dense"),
    ("moe_mha", "mha", "moe"),
    ("moe_gqa", "gqa", "moe"),
    ("moe_mla", "mla", "moe"),
]


def build_config(attn: str, model_type: str) -> dict:
    base = dict(
        vocab_size=64,
        context_length=16,
        emb_dim=32,
        n_heads=4,
        n_layers=2,
        drop_rate=0.0,
        norm_type="rmsnorm",
        qkv_bias=False,
        pos_encoding="rope",
        attn_impl=attn,
        attn_kernel="sdpa",
        n_experts=(4 if model_type == "moe" else 1),
        top_k=(2 if model_type == "moe" else 1),
        aux_loss_coef=0.01,
        expert_inner_dim=32,
        moe_dispatch="sorted",
        expert_stats=True,
    )
    if attn == "mha":
        base["n_kv_heads"] = 4
    elif attn == "gqa":
        base["n_kv_heads"] = 2
    else:
        base["n_kv_heads"] = None
        base["kv_lora_rank"] = 8
        base["qk_rope_head_dim"] = 4
    return base


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    generator = torch.Generator().manual_seed(INPUT_SEED)
    input_ids = torch.randint(0, 64, (2, 8), generator=generator)
    np.save(os.path.join(OUT_DIR, "input.npy"), input_ids.numpy().astype(np.int64))
    configs = {"model_seed": MODEL_SEED, "input_seed": INPUT_SEED, "variants": {}}
    for name, attn, model_type in VARIANTS:
        config = build_config(attn, model_type)
        torch.manual_seed(MODEL_SEED)
        model = GPTModel(GPTConfig(**config)).eval()
        with torch.no_grad():
            logits = model(input_ids).float()
        np.save(os.path.join(OUT_DIR, f"{name}.npy"), logits.numpy())
        weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        np.savez(os.path.join(OUT_DIR, f"{name}_weights.npz"), **weights)
        configs["variants"][name] = {"kind": f"{model_type}_{attn}", "config": config}
        print(name, logits.shape, logits.dtype, float(logits.mean()), float(logits.std()))
    with open(os.path.join(OUT_DIR, "configs.json"), "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()