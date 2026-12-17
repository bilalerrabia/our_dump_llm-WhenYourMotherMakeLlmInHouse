from typing import Any

import pytest
import torch

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import (
    GPTModel,
    active_param_count,
    kv_cache_bytes,
    param_count,
)


def tiny_config(**overrides: Any) -> GPTConfig:
    base: dict[str, Any] = dict(
        vocab_size=64,
        context_length=16,
        emb_dim=32,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        drop_rate=0.0,
        pos_encoding="rope",
        expert_inner_dim=None,
        attn_impl="mha",
    )
    base.update(overrides)
    return GPTConfig(**base)


def test_config_validation():
    with pytest.raises(ValueError):
        tiny_config(emb_dim=30)  # not divisible by 4 heads
    with pytest.raises(ValueError):
        tiny_config(n_kv_heads=3)  # 4 heads not divisible by 3
    with pytest.raises(ValueError):
        tiny_config(n_kv_heads=2, attn_impl="mha")
    with pytest.raises(ValueError):
        tiny_config(n_experts=2, top_k=3)
    with pytest.raises(ValueError):
        tiny_config(emb_dim=12)  # head_dim 3 is odd for RoPE


def test_default_attention_is_gqa():
    cfg = GPTConfig()
    assert cfg.attn_impl == "gqa"
    assert cfg.n_kv_heads < cfg.n_heads


def test_default_model_is_133_7m():
    cfg = GPTConfig()
    with torch.device("meta"):
        model = GPTModel(cfg)
    params = param_count(model)
    assert 133.6e6 <= params <= 133.8e6


def test_gqa_with_full_kv_heads_is_rejected():
    with pytest.raises(ValueError, match="gqa"):
        tiny_config(n_kv_heads=4, attn_impl="gqa")


def test_strict_config_validation_for_attention_and_removed_fields():
    with pytest.raises(ValueError, match="n_kv_heads"):
        tiny_config(attn_impl="mla", n_kv_heads=2)
    with pytest.raises(ValueError, match="rope"):
        tiny_config(attn_impl="mla", n_kv_heads=None, pos_encoding="learned")
    assert "capacity_factor" not in GPTConfig().to_dict()


def test_forward_shapes_for_learned_and_rope():
    x = torch.randint(0, 64, (2, 16))
    for pos in ("learned", "rope"):
        model = GPTModel(tiny_config(pos_encoding=pos)).eval()
        logits = model(x)
        assert logits.shape == (2, 16, 64)
        assert torch.isfinite(logits).all()
        if pos == "rope":
            assert model.pos_emb is None


def test_backward_produces_gradients():
    model = GPTModel(tiny_config())
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, 64), y.view(-1)
    )
    loss.backward()
    assert model.tok_emb.weight.grad is not None
    assert model.out_head.weight.grad is not None


def test_causal_mask_blocks_future_information():
    torch.manual_seed(0)
    model = GPTModel(tiny_config()).eval()
    x = torch.randint(0, 64, (1, 12))
    changed = x.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 64

    with torch.no_grad():
        a = model(x)
        b = model(changed)

    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-4)


def test_parameter_and_cache_counts():
    dense_cfg = tiny_config(n_kv_heads=4, attn_impl="mha")
    dense = GPTModel(dense_cfg)
    assert active_param_count(dense) == param_count(dense)

    gqa_cfg = tiny_config(n_kv_heads=2, attn_impl="gqa")
    gqa = GPTModel(gqa_cfg)
    assert kv_cache_bytes(gqa, 16) * 2 == kv_cache_bytes(dense, 16)

    moe_cfg = tiny_config(n_experts=4, top_k=2, expert_inner_dim=32)
    moe = GPTModel(moe_cfg)
    assert active_param_count(moe) < param_count(moe)


def test_moe_model_forward_and_aux_loss():
    cfg = tiny_config(n_experts=4, top_k=2, expert_inner_dim=32)
    model = GPTModel(cfg)
    x = torch.randint(0, 64, (2, 8))
    logits = model(x)

    assert logits.shape == (2, 8, 64)
    assert model.last_aux_loss is not None
    assert torch.isfinite(model.last_aux_loss)

    loss = logits.sum()
    loss.backward()
    assert model.trf_blocks[0].ff.router.gate.weight.grad is not None