import torch

from src.LLM_arch.attention import Attention
from src.LLM_arch.rope import RotaryEmbedding


def test_forward_preserves_shape():
    attn = Attention(32, 32, 8, 0.0, n_heads=4, n_kv_heads=4)
    x = torch.randn(2, 6, 32)
    assert attn(x).shape == x.shape


def _expand_kv(weight, n_kv_heads, group_size, head_dim):
    weight = weight.reshape(n_kv_heads, head_dim, -1)
    weight = weight.repeat_interleave(group_size, dim=0)
    return weight.reshape(n_kv_heads * group_size * head_dim, -1)


def test_gqa_matches_mha_with_duplicated_kv_heads():
    torch.manual_seed(0)
    d_in = d_out = 32
    context = 8
    n_heads = 4
    n_kv_heads = 2
    head_dim = d_out // n_heads

    mha = Attention(d_in, d_out, context, 0.0, n_heads, n_heads)
    gqa = Attention(d_in, d_out, context, 0.0, n_heads, n_kv_heads)

    mha.W_query.load_state_dict(gqa.W_query.state_dict())
    mha.out_proj.load_state_dict(gqa.out_proj.state_dict())

    for mha_layer, gqa_layer in ((mha.W_key, gqa.W_key), (mha.W_value, gqa.W_value)):
        mha_layer.weight.data.copy_(
            _expand_kv(gqa_layer.weight.data, n_kv_heads, n_heads // n_kv_heads, head_dim)
        )

    x = torch.randn(2, context, d_in)
    assert torch.allclose(mha(x), gqa(x), atol=1e-6)


def test_multi_query_attention_forward():
    attn = Attention(32, 32, 8, 0.0, n_heads=4, n_kv_heads=1)
    x = torch.randn(2, 5, 32)
    assert attn(x).shape == x.shape


def test_causal_mask_hides_future_tokens():
    torch.manual_seed(1)
    attn = Attention(16, 16, 8, 0.0, n_heads=2, n_kv_heads=2).eval()
    x = torch.randn(1, 6, 16)
    changed = x.clone()
    changed[:, -1] += 5.0

    out_a = attn(x)
    out_b = attn(changed)
    assert torch.allclose(out_a[:, :-1], out_b[:, :-1], atol=1e-6)
    assert not torch.allclose(out_a[:, -1], out_b[:, -1], atol=1e-4)


def test_attention_with_rope_and_offset():
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    attn = Attention(
        32, 32, 16, 0.0, n_heads=4, n_kv_heads=2, rope=rope
    )
    x = torch.randn(2, 5, 32)
    assert attn(x, position_offset=0).shape == x.shape
    assert attn(x, position_offset=3).shape == x.shape