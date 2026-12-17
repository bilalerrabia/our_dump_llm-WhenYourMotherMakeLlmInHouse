"""Cache-matched attention presets for the GQA/MLA/MHA comparison.

The GQA and MLA pairs below have identical KV-cache width per token per layer
(stored as 2 * n_kv_heads * head_dim for GQA and kv_lora_rank + rope dim for
MLA), assuming the default 12 heads of head_dim 64 and a 32-dim MLA rope slice.
"""

from dataclasses import dataclass

import torch

from .config import GPTConfig
from .model import GPTModel

ROPE_HEAD_DIM = 32
DEFAULT_EMB_DIM = 768
DEFAULT_N_HEADS = 12
DEFAULT_N_LAYERS = 21

ATTENTION_FIELDS = frozenset(
    {
        "attn_impl",
        "n_kv_heads",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "mla_kv_norm",
    }
)
# The expert width is the parameter-matching knob, so it may differ between
# variants when total parameters are matched.
MATCHED_KNOB_FIELDS = frozenset({"expert_inner_dim"})


@dataclass(frozen=True)
class CachePair:
    """A GQA/MLA pair with the same KV cache width."""

    name: str
    n_kv_heads: int
    kv_lora_rank: int
    rope_head_dim: int = ROPE_HEAD_DIM


CACHE_PAIRS: dict[str, CachePair] = {
    "gqa1_mla96": CachePair("gqa1_mla96", n_kv_heads=1, kv_lora_rank=96),
    "gqa2_mla224": CachePair("gqa2_mla224", n_kv_heads=2, kv_lora_rank=224),
    "gqa3_mla352": CachePair("gqa3_mla352", n_kv_heads=3, kv_lora_rank=352),
    "gqa6_mla736": CachePair("gqa6_mla736", n_kv_heads=6, kv_lora_rank=736),
}
PRIMARY_PAIR = "gqa2_mla224"
MHA_REFERENCE = "mha_ref"


def get_cache_pair(name: str) -> CachePair:
    try:
        return CACHE_PAIRS[name]
    except KeyError as exc:
        known = ", ".join(CACHE_PAIRS)
        raise ValueError(f"unknown cache pair {name!r}; known: {known}") from exc


def attention_kwargs(preset_name: str, variant: str) -> dict:
    """Return the attention-related GPTConfig kwargs for a preset/variant."""
    if preset_name == MHA_REFERENCE:
        if variant != "mha":
            raise ValueError("mha_ref preset only supports variant='mha'")
        return {"attn_impl": "mha", "n_kv_heads": None}
    pair = get_cache_pair(preset_name)
    if variant == "gqa":
        return {"attn_impl": "gqa", "n_kv_heads": pair.n_kv_heads}
    if variant == "mla":
        return {
            "attn_impl": "mla",
            "n_kv_heads": None,
            "kv_lora_rank": pair.kv_lora_rank,
            "qk_rope_head_dim": pair.rope_head_dim,
        }
    raise ValueError(f"preset {preset_name!r} does not define variant {variant!r}")


def assert_cache_pair(
    pair: str | CachePair,
    *,
    emb_dim: int = DEFAULT_EMB_DIM,
    n_heads: int = DEFAULT_N_HEADS,
) -> int:
    """Build the real GQA and MLA modules and assert equal cache widths.

    Returns the shared cache width (values per token per layer).
    """
    pair_obj = get_cache_pair(pair) if isinstance(pair, str) else pair
    base = dict(
        vocab_size=64,
        context_length=16,
        emb_dim=emb_dim,
        n_heads=n_heads,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        expert_inner_dim=None,
    )
    gqa_cfg = GPTConfig(
        **base,
        attn_impl="gqa",
        n_kv_heads=pair_obj.n_kv_heads,
    )
    mla_cfg = GPTConfig(
        **base,
        attn_impl="mla",
        n_kv_heads=None,
        kv_lora_rank=pair_obj.kv_lora_rank,
        qk_rope_head_dim=pair_obj.rope_head_dim,
    )
    with torch.device("meta"):
        gqa = GPTModel(gqa_cfg)
        mla = GPTModel(mla_cfg)
    gqa_cache = gqa.trf_blocks[0].att.cache_values_per_token()
    mla_cache = mla.trf_blocks[0].att.cache_values_per_token()
    if gqa_cache != mla_cache:
        raise AssertionError(
            f"cache mismatch for {pair_obj.name}: GQA={gqa_cache}, MLA={mla_cache}"
        )
    return gqa_cache


def assert_same_except_attention(
    cfg_a: GPTConfig,
    cfg_b: GPTConfig,
    *,
    allow_inner_dim_diff: bool = True,
) -> None:
    """Assert all non-attention config fields match between two variants.

    Attention fields in ``ATTENTION_FIELDS`` are ignored. ``expert_inner_dim``
    is ignored by default because it is the knob used to match total
    parameters; pass ``allow_inner_dim_diff=False`` to require it equal too.
    """
    ignored = set(ATTENTION_FIELDS)
    if allow_inner_dim_diff:
        ignored |= set(MATCHED_KNOB_FIELDS)
    a = cfg_a.to_dict()
    b = cfg_b.to_dict()
    diffs = {
        key: (a.get(key), b.get(key))
        for key in sorted(set(a) | set(b))
        if key not in ignored and a.get(key) != b.get(key)
    }
    if diffs:
        detail = ", ".join(f"{k}: {va!r} != {vb!r}" for k, (va, vb) in diffs.items())
        raise ValueError(f"configs differ outside the attention module: {detail}")
