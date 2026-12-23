"""Stage 4B tests: real KV cache for MHA/GQA/MLA and absorbed MLA."""

import copy
import math

import pytest
import torch

from src.LLM_arch.attention import Attention
from src.LLM_arch.cache import KVCache, resolve_dtype
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel, kv_cache_bytes
from src.LLM_arch.rope import RotaryEmbedding


def _cfg(kind: str, **overrides):
    base = dict(
        vocab_size=64,
        context_length=16,
        emb_dim=32,
        n_heads=4,
        n_kv_heads=None if kind in {"mha", "mla"} else 2,
        n_layers=2,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl=kind,
        expert_inner_dim=16,
        rope_max_len=16,
    )
    if kind == "mla":
        base.update(kv_lora_rank=8, qk_rope_head_dim=4)
    base.update(overrides)
    return GPTConfig(**base)


def _model(kind, *, moe=False, absorbed_cfg=False, **overrides):
    torch.manual_seed(0)
    if moe:
        overrides.setdefault("n_experts", 2)
        overrides.setdefault("top_k", 1)
    cfg = _cfg(kind, **overrides)
    return cfg, GPTModel(cfg).eval()


@torch.no_grad()
def _full_vs_cached(kind, *, absorbed=False, moe=False, batch=2, prompt_len=6,
                    chunks=(1, 1, 1, 1), cache_dtype=torch.float32, **overrides):
    cfg, model = _model(kind, moe=moe, **overrides)
    total = prompt_len + sum(chunks)
    ids = torch.randint(0, 64, (batch, total))
    full = model(ids)
    cache = KVCache(cfg, batch, total, dtype=cache_dtype)
    outs = [model(ids[:, :prompt_len], cache=cache, absorbed=absorbed)]
    offset = prompt_len
    for chunk in chunks:
        seg = ids[:, offset : offset + chunk]
        outs.append(model(seg, position_offset=offset, cache=cache, absorbed=absorbed))
        offset += chunk
    cached = torch.cat(outs, dim=1)
    return full, cached, cache, model


@pytest.mark.parametrize("kind", ["mha", "gqa", "mla"])
def test_cached_decode_matches_full_forward_all_variants(kind):
    full, cached, cache, _ = _full_vs_cached(kind)
    torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-4)
    assert cache.length == full.size(1)


def test_cached_decode_matches_full_forward_with_moe():
    for kind in ("mha", "gqa", "mla"):
        full, cached, _, _ = _full_vs_cached(kind, moe=True, prompt_len=4, chunks=(2, 1))
        torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-4)


def test_single_token_decode_and_nonzero_offset_batch2():
    for kind in ("mha", "gqa", "mla"):
        full, cached, _, _ = _full_vs_cached(kind, batch=2, prompt_len=4, chunks=(1, 1, 1))
        torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-4)


def test_mla_absorbed_matches_naive_prefill_and_decode():
    for moe in (False, True):
        full, naive, _, model = _full_vs_cached("mla", moe=moe, prompt_len=4, chunks=(1, 1, 1))
        _, absorbed, _, _ = _full_vs_cached(
            "mla", moe=moe, absorbed=True, prompt_len=4, chunks=(1, 1, 1)
        )
        torch.testing.assert_close(absorbed, naive, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(absorbed, full, atol=1e-5, rtol=1e-4)
        # Absorbed prefill also agrees with the full non-cached path.
        torch.manual_seed(0)
        ids = torch.randint(0, 64, (2, 6))
        with torch.no_grad():
            torch.testing.assert_close(
                model(ids, absorbed=True), model(ids), atol=1e-5, rtol=1e-4
            )


def test_absorbed_adds_no_parameters_or_state_dict_keys():
    torch.manual_seed(0)
    cfg = _cfg("mla")
    model = GPTModel(cfg)
    keys_before = set(model.state_dict().keys())
    params_before = sum(p.numel() for p in model.parameters())
    weight = model.trf_blocks[0].att.prepare_absorbed_weights()
    model_param_ids = {id(p) for p in model.parameters()}
    for value in weight.values():
        if value is not None and isinstance(value, torch.nn.Parameter):
            assert id(value) in model_param_ids
    assert set(model.state_dict().keys()) == keys_before
    assert sum(p.numel() for p in model.parameters()) == params_before


def test_cache_shapes_dtype_and_nbytes_formula():
    for kind in ("mha", "gqa", "mla"):
        cfg, model = _model(kind)
        tokens = 5
        for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
            cache = KVCache(cfg, 1, tokens, dtype=resolve_dtype(dtype_name))
            assert cache.nbytes() == 0
            ids = torch.randint(0, 64, (1, tokens))
            with torch.no_grad():
                model(ids, cache=cache)
            per_layer = sum(
                block.att.cache_values_per_token() for block in model.trf_blocks
            )
            expected = per_layer * tokens * torch.tensor([], dtype=dtype).element_size()
            assert cache.nbytes() == expected
            assert cache.nbytes() == kv_cache_bytes(
                model, tokens, bytes_per_value=2 if dtype == torch.float16 else 4
            )
            if kind == "mla":
                for layer in cache.layers:
                    assert layer.c_kv is not None and layer.k_pe is not None
                    assert layer.k is None and layer.v is None
                    assert layer.c_kv.shape == (1, tokens, 8)
                    assert layer.k_pe.shape == (1, tokens, 4)
                    assert layer.c_kv.dtype == dtype and layer.k_pe.dtype == dtype
            else:
                n_kv = 4 if kind == "mha" else 2
                for layer in cache.layers:
                    assert layer.k.shape == (1, n_kv, tokens, 8)
                    assert layer.v.shape == (1, n_kv, tokens, 8)
                    assert layer.k.dtype == dtype and layer.v.dtype == dtype
                    if kind == "gqa":
                        assert layer.k.shape[1] == 2  # n_kv, not n_heads
            cache.reset()
            assert cache.nbytes() == 0
            assert cache.length == 0


def test_gqa_cache_is_post_rope_and_never_repeated():
    torch.manual_seed(0)
    cfg = _cfg("gqa")
    model = GPTModel(cfg).eval()
    ids = torch.randint(0, 64, (1, 6))
    cache = KVCache(cfg, 1, 6, dtype=torch.float32)
    with torch.no_grad():
        model(ids, cache=cache)
    block = model.trf_blocks[0].att
    x = model.tok_emb(ids)
    x = model.trf_blocks[0].norm1(x)
    k = block.W_key(x).view(1, 6, block.n_kv_heads, block.head_dim).transpose(1, 2)
    q = block.W_query(x).view(1, 6, block.n_heads, block.head_dim).transpose(1, 2)
    _, k_rope = model.rope(q, k, 0)
    assert torch.allclose(cache.layer(0).k, k_rope, atol=1e-6)
    assert not torch.allclose(cache.layer(0).k, k, atol=1e-4)
    assert cache.layer(0).k.size(1) == block.n_kv_heads
    assert cache.layer(0).v.size(1) == block.n_kv_heads


def test_cached_prefill_is_causal():
    torch.manual_seed(0)
    cfg, model = _model("gqa")
    ids = torch.randint(0, 64, (1, 6))
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 64
    with torch.no_grad():
        c1 = KVCache(cfg, 1, 6)
        c2 = KVCache(cfg, 1, 6)
        a = model(ids, cache=c1)
        b = model(changed, cache=c2)
        # Cached chunked prefill with offset also blocks future tokens.
        c3 = KVCache(cfg, 1, 6)
        a_chunk = torch.cat(
            [
                model(ids[:, :3], cache=c3),
                model(ids[:, 3:], position_offset=3, cache=c3),
            ],
            dim=1,
        )
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)
    assert not torch.allclose(a[:, 4:], b[:, 4:], atol=1e-4)
    torch.testing.assert_close(a_chunk, a, atol=1e-5, rtol=1e-4)


def test_rope_extends_beyond_training_context_for_inference():
    torch.manual_seed(0)
    cfg = _cfg("gqa", context_length=8, rope_max_len=16)
    model = GPTModel(cfg).eval()
    assert model.rope.max_seq_len == 16
    cache = KVCache(cfg, 1, 16)
    with torch.no_grad():
        # Full non-cache still rejects training-context overflow.
        with pytest.raises(ValueError):
            model(torch.randint(0, 64, (1, 9)))
        logits = model(torch.randint(0, 64, (1, 12)), cache=cache)
    assert logits.shape == (1, 12, 64)
    assert torch.isfinite(logits).all()
    assert cache.length == 12

    rope = RotaryEmbedding(head_dim=8, max_seq_len=4)
    q = torch.randn(1, 2, 6, 8)
    k = torch.randn(1, 2, 6, 8)
    with pytest.raises(ValueError):
        rope(q, k, 0)
    rope.ensure_len(8)
    qa, ka = rope(q, k, 0)
    rope_long = RotaryEmbedding(head_dim=8, max_seq_len=8)
    qb, kb = rope_long(q, k, 0)
    torch.testing.assert_close(qa, qb)
    torch.testing.assert_close(ka, kb)


def test_fp16_cache_dtype_tolerance():
    cfg, model = _model("mla")
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        full = model(ids)
        cache = KVCache(cfg, 1, 6, dtype=torch.float16)
        p = model(ids[:, :4], cache=cache)
        d1 = model(ids[:, 4:5], position_offset=4, cache=cache)
        d2 = model(ids[:, 5:6], position_offset=5, cache=cache)
        cached = torch.cat([p, d1, d2], dim=1)
    assert cache.layer(0).c_kv.dtype == torch.float16
    torch.testing.assert_close(cached, full, atol=5e-2, rtol=5e-2)


def test_cached_matches_full_for_attention_module_directly():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    attn = Attention(32, 32, 16, 0.0, 4, n_kv_heads=2, rope=rope).eval()
    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        full = attn(x)
        cache = KVCache(
            type("C", (), {"n_layers": 1})(), 2, 7, dtype=torch.float32
        )
        a = attn(x[:, :4], cache=cache.layer(0))
        b = attn(x[:, 4:], position_offset=4, cache=cache.layer(0))
        torch.testing.assert_close(torch.cat([a, b], dim=1), full, atol=1e-5, rtol=1e-4)