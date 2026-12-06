import torch

from src.LLM_arch.rope import RotaryEmbedding, rotate_half


def _qk(batch=2, heads=3, tokens=16, head_dim=16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, heads, tokens, head_dim, generator=gen)
    k = torch.randn(batch, heads, tokens, head_dim, generator=gen)
    return q, k


def test_rotate_half_pairs_halves():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert torch.equal(rotate_half(x), torch.tensor([[-3.0, -4.0, 1.0, 2.0]]))


def test_identity_at_position_zero():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    q, k = _qk()
    q_rot, k_rot = rope(q, k, position_offset=0)
    assert torch.allclose(q_rot[:, :, :1], q[:, :, :1], atol=1e-6)
    assert torch.allclose(k_rot[:, :, :1], k[:, :, :1], atol=1e-6)


def test_rotation_preserves_norms():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    q, k = _qk()
    q_rot, k_rot = rope(q, k)
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5)


def test_dot_product_depends_on_relative_distance():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    gen = torch.Generator().manual_seed(0)
    q_row = torch.randn(2, 3, 1, 16, generator=gen)
    k_row = torch.randn(2, 3, 1, 16, generator=gen)
    q = q_row.expand(2, 3, 16, 16)
    k = k_row.expand(2, 3, 16, 16)
    q_rot, k_rot = rope(q, k)

    def score(m, n):
        return (q_rot[:, :, m] * k_rot[:, :, n]).sum(dim=-1)

    # same vector, same relative distance (3) at different absolute positions
    assert torch.allclose(score(2, 5), score(9, 12), atol=1e-5)
    assert torch.allclose(score(0, 3), score(9, 12), atol=1e-5)
    # different distance -> different score (sanity: not constant)
    assert not torch.allclose(score(0, 3), score(0, 7), atol=1e-4)


def test_position_offset_matches_sliced_sequence():
    rope = RotaryEmbedding(head_dim=8, max_seq_len=32)
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(1, 2, 8, 8, generator=gen)

    q_offset, _ = rope(q.clone(), q.clone(), position_offset=5)

    full = torch.randn(1, 2, 13, 8, generator=gen)
    full[:, :, 5:13] = q
    full_rot, _ = rope(full, full, position_offset=0)

    assert torch.allclose(q_offset, full_rot[:, :, 5:13], atol=1e-6)