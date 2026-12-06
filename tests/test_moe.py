import torch

from src.LLM_arch.layers import FeedForward
from src.LLM_arch.moe import MoE, Router, load_balancing_loss


def test_single_expert_top1_matches_dense_ffn():
    torch.manual_seed(0)
    dense = FeedForward(16, 32)
    moe = MoE(emb_dim=16, n_experts=1, top_k=1, inner_dim=32)
    moe.experts[0].load_state_dict(dense.state_dict())

    x = torch.randn(2, 5, 16)
    assert torch.allclose(moe(x), dense(x), atol=1e-6)


def test_identical_experts_match_dense_ffn_for_top2():
    torch.manual_seed(0)
    dense = FeedForward(16, 32)
    moe = MoE(emb_dim=16, n_experts=4, top_k=2, inner_dim=32)
    for expert in moe.experts:
        expert.load_state_dict(dense.state_dict())

    x = torch.randn(3, 4, 16)
    # Gate weights renormalize to 1, so identical experts collapse to the FFN.
    assert torch.allclose(moe(x), dense(x), atol=1e-6)


def test_router_weights_sum_to_one():
    torch.manual_seed(2)
    router = Router(emb_dim=16, n_experts=4, top_k=2)
    top_probs, top_idx, all_probs = router(torch.randn(10, 16))

    assert torch.allclose(top_probs.sum(dim=-1), torch.ones(10), atol=1e-6)
    assert torch.allclose(all_probs.sum(dim=-1), torch.ones(10), atol=1e-6)
    assert top_idx.shape == (10, 2)
    assert top_probs.shape == (10, 2)


def test_load_balancing_loss_uniform_and_skewed():
    n_tokens, n_experts = 100, 4

    uniform_probs = torch.full((n_tokens, n_experts), 1.0 / n_experts)
    uniform_idx = torch.stack(
        [torch.arange(n_tokens) % n_experts, (torch.arange(n_tokens) + 1) % n_experts],
        dim=1,
    )
    assert torch.allclose(
        load_balancing_loss(uniform_probs, uniform_idx, n_experts),
        torch.tensor(1.0),
        atol=1e-5,
    )

    skewed_probs = torch.zeros(n_tokens, n_experts)
    skewed_probs[:, 0] = 1.0
    skewed_idx = torch.zeros(n_tokens, 1, dtype=torch.long)
    skewed = load_balancing_loss(skewed_probs, skewed_idx, n_experts)
    assert skewed > 2.0


def test_moe_aux_loss_is_tracked():
    torch.manual_seed(3)
    moe = MoE(emb_dim=16, n_experts=3, top_k=1, inner_dim=32)
    moe(torch.randn(2, 5, 16))
    assert moe.last_aux_loss is not None
    assert moe.last_aux_loss.ndim == 0