"""MLA tests: shape/count, MHA reduction at full rank, cache, decoupled RoPE."""

import math
from typing import Any

import pytest
import torch

from src.LLM_arch.attention import Attention
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.mla import MultiHeadLatentAttention
from src.LLM_arch.model import GPTModel, kv_cache_bytes
from src.LLM_arch.rope import RotaryEmbedding
from src.train import build_config, parse_args, train_model

D_IN = 32
N_HEADS = 4
HEAD_DIM = D_IN // N_HEADS  # 8


def mla_module(
    *,
    kv_lora_rank: int = 8,
    qk_rope_head_dim: int = 4,
    rope: bool = True,
    kv_norm: bool = False,
) -> MultiHeadLatentAttention:
    return MultiHeadLatentAttention(
        d_in=D_IN,
        d_out=D_IN,
        context_length=16,
        dropout=0.0,
        n_heads=N_HEADS,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        rope=RotaryEmbedding(qk_rope_head_dim, 16) if rope and qk_rope_head_dim else None,
        kv_norm=kv_norm,
    )


def test_mla_forward_shape_and_parameter_formula():
    torch.manual_seed(0)
    module = mla_module()
    x = torch.randn(2, 6, D_IN)
    out = module(x)

    assert out.shape == (2, 6, D_IN)
    assert torch.isfinite(out).all()

    # d*r + d*dr + 2*r*H*dn + d*H*dn + d*H*dr + (H*dn)*d + d (out_proj bias)
    rank, rope_dim = 8, 4
    nope_dim = HEAD_DIM - rope_dim
    expected = (
        D_IN * rank
        + D_IN * rope_dim
        + 2 * rank * N_HEADS * nope_dim
        + D_IN * N_HEADS * nope_dim
        + D_IN * N_HEADS * rope_dim
        + (N_HEADS * nope_dim) * D_IN
        + D_IN
    )
    assert sum(p.numel() for p in module.parameters()) == expected


def test_mla_full_rank_reduces_to_mha():
    """kv_lora_rank == n_heads*d_nope with no rope is MHA, re-parameterized."""
    torch.manual_seed(0)
    mha = Attention(
        d_in=D_IN,
        d_out=D_IN,
        context_length=16,
        dropout=0.0,
        n_heads=N_HEADS,
        n_kv_heads=N_HEADS,
        rope=None,
    )
    mla = MultiHeadLatentAttention(
        d_in=D_IN,
        d_out=D_IN,
        context_length=16,
        dropout=0.0,
        n_heads=N_HEADS,
        kv_lora_rank=N_HEADS * HEAD_DIM,
        qk_rope_head_dim=0,
        rope=None,
    )

    with torch.no_grad():
        mha.W_query.weight.copy_(mla.W_q_nope.weight)
        mha.W_key.weight.copy_(mla.W_uk.weight @ mla.W_dkv.weight)
        mha.W_value.weight.copy_(mla.W_uv.weight @ mla.W_dkv.weight)
        mha.out_proj.weight.copy_(mla.out_proj.weight)
        mha.out_proj.bias.copy_(mla.out_proj.bias)

    x = torch.randn(2, 6, D_IN)
    torch.testing.assert_close(mha(x), mla(x), atol=1e-5, rtol=1e-4)


def test_mla_cache_is_smaller_than_gqa_and_mha():
    def cfg(**overrides: Any) -> GPTConfig:
        base: dict[str, Any] = dict(
            vocab_size=64,
            context_length=16,
            emb_dim=D_IN,
            n_heads=N_HEADS,
            n_layers=2,
            drop_rate=0.0,
            pos_encoding="rope",
            expert_inner_dim=None,
        )
        base.update(overrides)
        return GPTConfig(**base)

    mha = GPTModel(cfg(attn_impl="mha", n_kv_heads=N_HEADS))
    gqa = GPTModel(cfg(attn_impl="gqa", n_kv_heads=2))
    mla = GPTModel(cfg(attn_impl="mla", kv_lora_rank=8, qk_rope_head_dim=4))

    mha_bytes, gqa_bytes, mla_bytes = (
        kv_cache_bytes(m, 16) for m in (mha, gqa, mla)
    )
    # fp32: (values per token) * seq * layers * 4 bytes
    assert mla_bytes == (8 + 4) * 16 * 2 * 4
    assert mla_bytes < gqa_bytes < mha_bytes
    assert mla.trf_blocks[0].att.cache_values_per_token() == 12


def test_mla_rope_is_decoupled_from_the_latent_part():
    torch.manual_seed(0)
    rotary = mla_module()
    plain = mla_module(rope=False)
    plain.load_state_dict(rotary.state_dict())
    x = torch.randn(1, 6, D_IN)

    # RoPE is relative: shifting q and k by the same offset is a no-op here.
    torch.testing.assert_close(rotary(x, 0), rotary(x, 5), atol=1e-5, rtol=1e-5)

    # With the rotary projections zeroed, the table has nothing to rotate, so
    # a model with and without it are the same function: rotation touches only
    # the decoupled slice and cannot leak into the non-rope path.
    with torch.no_grad():
        for module in (rotary, plain):
            assert module.W_k_rope is not None and module.W_q_rope is not None
            module.W_k_rope.weight.zero_()
            module.W_q_rope.weight.zero_()
    torch.testing.assert_close(rotary(x), plain(x), atol=1e-6, rtol=1e-5)

    # Positive control: with nonzero rotary weights the table must matter.
    torch.manual_seed(0)
    rotary = mla_module()
    plain = mla_module(rope=False)
    plain.load_state_dict(rotary.state_dict())
    assert not torch.allclose(rotary(x), plain(x), atol=1e-4)


def test_mla_causal_mask_blocks_future_information():
    torch.manual_seed(0)
    module = mla_module()
    x = torch.randn(1, 12, D_IN)
    changed = x.clone()
    changed[0, -1] += 1.0

    with torch.no_grad():
        a = module(x)
        b = module(changed)

    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-4)


def test_model_builds_mla_and_rotates_only_the_rope_slice():
    cfg = GPTConfig(
        vocab_size=64,
        context_length=16,
        emb_dim=D_IN,
        n_heads=N_HEADS,
        n_layers=2,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="mla",
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        expert_inner_dim=None,
    )
    model = GPTModel(cfg)
    assert isinstance(model.trf_blocks[0].att, MultiHeadLatentAttention)
    assert model.pos_emb is None
    assert model.rope_dim == 4 and model.rope.head_dim == 4

    logits = model(torch.randint(0, 64, (2, 8)))
    assert logits.shape == (2, 8, 64)
    assert torch.isfinite(logits).all()


def test_config_derives_and_validates_mla_widths():
    cfg = GPTConfig(emb_dim=128, n_heads=4, attn_impl="mla")
    assert cfg.head_dim == 32
    assert cfg.kv_lora_rank == 32  # emb_dim // 4
    assert cfg.qk_rope_head_dim == 16  # half a head, even
    assert cfg.to_dict()["kv_lora_rank"] == 32

    with pytest.raises(ValueError, match="even"):
        GPTConfig(emb_dim=128, n_heads=4, attn_impl="mla", qk_rope_head_dim=7)
    with pytest.raises(ValueError, match=r"< head_dim"):
        GPTConfig(emb_dim=128, n_heads=4, attn_impl="mla", qk_rope_head_dim=32)
    with pytest.raises(ValueError, match="kv_lora_rank"):
        GPTConfig(emb_dim=128, n_heads=4, attn_impl="mla", kv_lora_rank=0)


def test_mla_trains_briefly():
    cfg = GPTConfig(
        vocab_size=64,
        context_length=8,
        emb_dim=D_IN,
        n_heads=N_HEADS,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="mla",
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        expert_inner_dim=16,
    )
    data = torch.randint(0, 64, (128,))
    metrics, model = train_model(
        cfg,
        data[:100],
        data[100:],
        steps=2,
        batch_size=2,
        lr=1e-3,
        weight_decay=0.0,
        grad_clip=1.0,
        eval_every=1,
        eval_batches=1,
        seed=0,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
    )

    assert metrics["config"]["attn_impl"] == "mla"
    assert math.isfinite(metrics["final_val_loss"])
    assert model.trf_blocks[0].att.W_dkv.weight.grad is not None


def test_cli_accepts_mla_and_propagates_its_widths():
    args = parse_args(
        ["--attn", "mla", "--emb-dim", "128", "--n-heads", "4",
         "--kv-lora-rank", "24", "--qk-rope-head-dim", "8"]
    )
    cfg = build_config(args, vocab_size=64)
    assert cfg.attn_impl == "mla"
    assert cfg.kv_lora_rank == 24
    assert cfg.qk_rope_head_dim == 8
    assert cfg.mla_kv_norm is False


def test_mla_kv_norm_flag_and_parameter_delta():
    torch.manual_seed(0)
    plain = mla_module(kv_norm=False)
    normed = mla_module(kv_norm=True)
    x = torch.randn(2, 6, D_IN)
    assert normed(x).shape == x.shape
    assert torch.isfinite(normed(x)).all()
    assert sum(p.numel() for p in normed.parameters()) == (
        sum(p.numel() for p in plain.parameters()) + 8  # one scale per rank dim
    )
    assert [n for n, _ in normed.named_parameters() if "kv_norm" in n] == [
        "kv_norm.scale"
    ]

    args = parse_args(["--attn", "mla", "--mla-kv-norm"])
    cfg = build_config(args, vocab_size=64)
    assert cfg.mla_kv_norm is True


def test_mla_cli_rejects_n_kv_heads_and_learned_positions():
    with pytest.raises(ValueError, match="n-kv-heads"):
        build_config(parse_args(["--attn", "mla", "--n-kv-heads", "2"]), vocab_size=64)
    with pytest.raises(ValueError, match="rope"):
        build_config(parse_args(["--attn", "mla", "--pos", "learned"]), vocab_size=64)


def test_cli_strict_attention_flags():
    cfg = build_config(parse_args(["--attn", "mha"]), vocab_size=64)
    assert cfg.attn_impl == "mha" and cfg.n_kv_heads == cfg.n_heads
    with pytest.raises(ValueError, match="n-kv-heads"):
        build_config(parse_args(["--attn", "mha", "--n-kv-heads", "2"]), vocab_size=64)
    with pytest.raises(ValueError, match="gqa"):
        build_config(parse_args(["--attn", "gqa", "--n-kv-heads", "12"]), vocab_size=64)
    with pytest.raises(ValueError, match="n-kv-heads"):
        build_config(parse_args(["--attn", "gqa"]), vocab_size=64)
    cfg_gqa = build_config(parse_args(["--attn", "gqa", "--n-kv-heads", "2"]), vocab_size=64)
    assert cfg_gqa.n_kv_heads == 2