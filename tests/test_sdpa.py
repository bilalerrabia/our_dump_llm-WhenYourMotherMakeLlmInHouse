"""SDPA wrapper tests: equivalence to manual for MHA/GQA/MLA and fallbacks."""

import copy

import torch
import torch.nn.functional as F

from src.LLM_arch import sdpa as sdpa_ops
from src.LLM_arch.attention import Attention
from src.LLM_arch.mla import MultiHeadLatentAttention
from src.LLM_arch.rope import RotaryEmbedding


def _pair(module_cls, kwargs):
    torch.manual_seed(0)
    sdpa = module_cls(**kwargs, attn_kernel="sdpa")
    manual = copy.deepcopy(sdpa)
    manual.attn_kernel = "manual"
    return sdpa, manual


def test_sdpa_matches_manual_mha_gqa_mla_fp32():
    torch.manual_seed(1)
    x = torch.randn(2, 7, 32)

    mha_s, mha_m = _pair(
        Attention,
        dict(d_in=32, d_out=32, context_length=8, dropout=0.0, n_heads=4, n_kv_heads=4),
    )
    gqa_s, gqa_m = _pair(
        Attention,
        dict(d_in=32, d_out=32, context_length=8, dropout=0.0, n_heads=4, n_kv_heads=2),
    )
    rope = RotaryEmbedding(head_dim=4, max_seq_len=16)
    mla_s, mla_m = _pair(
        MultiHeadLatentAttention,
        dict(
            d_in=32,
            d_out=32,
            context_length=8,
            dropout=0.0,
            n_heads=4,
            kv_lora_rank=8,
            qk_rope_head_dim=4,
            rope=rope,
        ),
    )
    for sdpa_mod, manual_mod in ((mha_s, mha_m), (gqa_s, gqa_m), (mla_s, mla_m)):
        out_s = sdpa_mod(x)
        backend = sdpa_mod.last_backend
        out_m = manual_mod(x)
        assert manual_mod.last_backend == "manual"
        assert "sdpa" in backend
        torch.testing.assert_close(out_s, out_m, atol=1e-5, rtol=1e-4)


def test_gqa_sdpa_tries_enable_gqa_without_repeat():
    calls = []
    original = F.scaled_dot_product_attention

    def recording(q, k, v, **kwargs):
        calls.append((q.shape, k.shape, v.shape, kwargs))
        return original(q, k, v, **kwargs)

    torch.manual_seed(0)
    attn = Attention(32, 32, 8, 0.0, 4, n_kv_heads=2)
    old = sdpa_ops.F.scaled_dot_product_attention
    sdpa_ops.F.scaled_dot_product_attention = recording
    try:
        attn(torch.randn(2, 6, 32))
    finally:
        sdpa_ops.F.scaled_dot_product_attention = old
    assert calls
    q_shape, k_shape, v_shape, kwargs = calls[0]
    assert q_shape[1] == 4 and k_shape[1] == 2 and v_shape[1] == 2
    assert kwargs.get("enable_gqa") is True
    assert attn.last_backend == "sdpa_enable_gqa"


def test_gqa_repeat_fallback_matches_manual_when_enable_gqa_rejected():
    original = F.scaled_dot_product_attention

    def no_enable_gqa(q, k, v, **kwargs):
        if kwargs.get("enable_gqa"):
            raise TypeError("enable_gqa unsupported")
        return original(q, k, v, **kwargs)

    torch.manual_seed(2)
    sdpa_mod = Attention(32, 32, 8, 0.0, 4, n_kv_heads=2)
    manual_mod = copy.deepcopy(sdpa_mod)
    manual_mod.attn_kernel = "manual"
    x = torch.randn(2, 5, 32)
    old = sdpa_ops.F.scaled_dot_product_attention
    sdpa_ops.F.scaled_dot_product_attention = no_enable_gqa
    try:
        out = sdpa_mod(x)
    finally:
        sdpa_ops.F.scaled_dot_product_attention = old
    assert sdpa_mod.last_backend == "sdpa_gqa_repeat_fallback"
    torch.testing.assert_close(out, manual_mod(x), atol=1e-5, rtol=1e-4)


def test_mla_pad_v_fallback_matches_manual_and_preserves_shape():
    original = F.scaled_dot_product_attention
    seen = []

    def no_mismatched_dims(q, k, v, **kwargs):
        seen.append((q.size(-1), v.size(-1)))
        if q.size(-1) != v.size(-1):
            raise RuntimeError("qk dim must equal v dim")
        return original(q, k, v, **kwargs)

    torch.manual_seed(3)
    rope = RotaryEmbedding(head_dim=4, max_seq_len=16)
    sdpa_mod = MultiHeadLatentAttention(
        32, 32, 8, 0.0, 4, kv_lora_rank=8, qk_rope_head_dim=4, rope=rope
    )
    manual_mod = copy.deepcopy(sdpa_mod)
    manual_mod.attn_kernel = "manual"
    x = torch.randn(2, 6, 32)
    old = sdpa_ops.F.scaled_dot_product_attention
    sdpa_ops.F.scaled_dot_product_attention = no_mismatched_dims
    try:
        out = sdpa_mod(x)
    finally:
        sdpa_ops.F.scaled_dot_product_attention = old
    assert sdpa_mod.last_backend == "sdpa_pad_v_fallback"
    assert any(q_dim == 8 and v_dim == 4 for q_dim, v_dim in seen)
    assert any(q_dim == 8 and v_dim == 8 for q_dim, v_dim in seen)
    assert out.shape == x.shape
    torch.testing.assert_close(out, manual_mod(x), atol=1e-5, rtol=1e-4)


def test_sdpa_wrapper_direct_shapes_and_backend_names():
    torch.manual_seed(4)
    q = torch.randn(1, 4, 6, 8)
    k = torch.randn(1, 4, 6, 8)
    v = torch.randn(1, 4, 6, 8)
    out_s = sdpa_ops.sdpa_attention(q, k, v, is_causal=True)
    backend_s = sdpa_ops.LAST_BACKEND
    out_m = sdpa_ops.sdpa_attention(q, k, v, is_causal=True, kernel="manual")
    assert sdpa_ops.LAST_BACKEND == "manual"
    assert backend_s in {
        "sdpa",
        "sdpa_enable_gqa",
        "sdpa_pad_v_fallback",
        "sdpa_gqa_repeat_fallback",
        "manual_fallback",
    }
    torch.testing.assert_close(out_s, out_m, atol=1e-5, rtol=1e-4)
    # Non-rope MLA shape fallback without monkeypatching: compare direct call
    # with E_qk=8 and E_v=4 to manual.
    v_small = torch.randn(1, 4, 6, 4)
    out_s2 = sdpa_ops.sdpa_attention(q, k, v_small, is_causal=True)
    out_m2 = sdpa_ops.sdpa_attention(q, k, v_small, is_causal=True, kernel="manual")
    assert out_s2.shape == (1, 4, 6, 4)
    torch.testing.assert_close(out_s2, out_m2, atol=1e-5, rtol=1e-4)


def test_manual_causal_matches_unmasked_and_dropout_disabled_in_eval():
    torch.manual_seed(5)
    attn = Attention(32, 32, 8, 0.2, 4, n_kv_heads=2)
    x = torch.randn(2, 5, 32)
    attn.eval()
    a = attn(x)
    b = attn(x)
    assert torch.allclose(a, b)
    # causal property still holds with dropout 0 in eval
    changed = x.clone()
    changed[:, -1] += 5.0
    c = attn(changed)
    assert torch.allclose(a[:, :-1], c[:, :-1], atol=1e-5)