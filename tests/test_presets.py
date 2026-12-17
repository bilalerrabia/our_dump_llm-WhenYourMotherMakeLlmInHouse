"""Cache-matched presets: pair widths, equality assertion, fairness check."""

import pytest

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.presets import (
    CACHE_PAIRS,
    PRIMARY_PAIR,
    ROPE_HEAD_DIM,
    assert_cache_pair,
    assert_same_except_attention,
    attention_kwargs,
    get_cache_pair,
)


def test_cache_pair_table_and_widths():
    expected = {
        "gqa1_mla96": (1, 96, 128),
        "gqa2_mla224": (2, 224, 256),
        "gqa3_mla352": (3, 352, 384),
        "gqa6_mla736": (6, 736, 768),
    }
    assert list(CACHE_PAIRS) == list(expected)
    assert PRIMARY_PAIR == "gqa2_mla224"
    assert ROPE_HEAD_DIM == 32
    for name, (n_kv, rank, width) in expected.items():
        pair = get_cache_pair(name)
        assert pair.n_kv_heads == n_kv
        assert pair.kv_lora_rank == rank
        assert assert_cache_pair(name) == width
        assert attention_kwargs(name, "gqa")["n_kv_heads"] == n_kv
        assert attention_kwargs(name, "mla")["kv_lora_rank"] == rank


def test_unknown_preset_rejected():
    with pytest.raises(ValueError, match="unknown cache pair"):
        get_cache_pair("nope")
    with pytest.raises(ValueError, match="mha_ref"):
        attention_kwargs("mha_ref", "gqa")


def _pair_configs(**overrides):
    base = dict(
        vocab_size=64,
        context_length=16,
        emb_dim=256,
        n_heads=4,
        n_layers=2,
        drop_rate=0.0,
        norm_type="rmsnorm",
        pos_encoding="rope",
        expert_inner_dim=128,
    )
    base.update(overrides)
    gqa = GPTConfig(
        **base,
        **attention_kwargs("gqa2_mla224", "gqa"),
    )
    mla = GPTConfig(
        **{**base, "expert_inner_dim": 176},
        **attention_kwargs("gqa2_mla224", "mla"),
    )
    return gqa, mla


def test_assert_same_except_attention_passes_for_matched_pair():
    gqa, mla = _pair_configs()
    assert_same_except_attention(gqa, mla)
    # inner dim is the parameter-matching knob and is allowed by default only
    with pytest.raises(ValueError, match="expert_inner_dim"):
        assert_same_except_attention(gqa, mla, allow_inner_dim_diff=False)


def test_assert_same_except_attention_catches_non_attention_differences():
    gqa, _ = _pair_configs()
    for overrides in (
        {"drop_rate": 0.1},
        {"norm_type": "layernorm"},
        {"n_experts": 4, "top_k": 2},
        {"pos_encoding": "learned"},
    ):
        other = GPTConfig(**{**gqa.to_dict(), **overrides})
        with pytest.raises(ValueError):
            assert_same_except_attention(gqa, other)
