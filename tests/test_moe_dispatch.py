"""MoE sorted-by-expert dispatch equivalence and router stats tests."""

import copy
import math

import torch

from src.LLM_arch.moe import (
    MoE,
    compute_router_stats,
    dispatch_sorted,
    load_balancing_loss,
    stats_to_json,
)


def _backward_grads(moe, x, weight_seed=0):
    moe.zero_grad(set_to_none=True)
    torch.manual_seed(weight_seed)
    upstream = torch.randn(x.size(0), x.size(1), x.size(2))
    out = moe(x)
    (out * upstream).sum().backward()
    grads = {
        name: None if p.grad is None else p.grad.detach().clone()
        for name, p in moe.named_parameters()
    }
    return out.detach(), grads, moe.last_aux_loss.detach()


def test_sorted_dispatch_matches_loop_outputs_gradients_and_aux():
    torch.manual_seed(0)
    base = MoE(emb_dim=16, n_experts=4, top_k=2, inner_dim=32, dispatch="sorted")
    loop = copy.deepcopy(base)
    loop.dispatch = "loop"
    x = torch.randn(3, 5, 16)

    out_sorted, grads_sorted, aux_sorted = _backward_grads(base, x)
    out_loop, grads_loop, aux_loop = _backward_grads(loop, x)
    assert torch.allclose(out_sorted, out_loop, atol=1e-6)
    assert torch.allclose(aux_sorted, aux_loop, atol=1e-6)
    assert set(grads_sorted) == set(grads_loop)
    for name in grads_sorted:
        gs, gl = grads_sorted[name], grads_loop[name]
        if gs is None or gl is None:
            assert gs is None and gl is None, name
        else:
            assert torch.allclose(gs, gl, atol=1e-6), name


def test_sorted_dispatch_matches_loop_with_an_expert_receiving_zero_tokens():
    torch.manual_seed(1)
    base = MoE(emb_dim=16, n_experts=4, top_k=2, inner_dim=32, dispatch="sorted")
    # Force experts 2 and 3 to never win a top-k slot.
    with torch.no_grad():
        base.router.gate.weight.zero_()
        base.router.gate.weight[0].fill_(1.0)
        base.router.gate.weight[1].fill_(0.5)
        base.router.gate.weight[2].fill_(-10.0)
        base.router.gate.weight[3].fill_(-20.0)
    loop = copy.deepcopy(base)
    loop.dispatch = "loop"
    x = torch.ones(2, 4, 16) + 0.1 * torch.randn(2, 4, 16)

    out_sorted, grads_sorted, _ = _backward_grads(base, x)
    out_loop, grads_loop, _ = _backward_grads(loop, x)
    assert torch.allclose(out_sorted, out_loop, atol=1e-6)
    # Experts 2,3 untouched -> no grads; experts 0,1 match loop exactly.
    for name, grad in grads_sorted.items():
        if name.startswith("experts.2.") or name.startswith("experts.3."):
            assert grad is None or torch.count_nonzero(grad) == 0
        else:
            assert torch.allclose(grad, grads_loop[name], atol=1e-6), name
    stats = stats_to_json(base.last_stats)
    assert stats["tokens_per_expert"][2] == 0.0
    assert stats["tokens_per_expert"][3] == 0.0
    assert abs(sum(stats["tokens_per_expert"]) - 1.0) < 1e-6


def test_forward_loop_reference_and_forward_agree_inside_dense_model():
    torch.manual_seed(2)
    moe = MoE(emb_dim=16, n_experts=4, top_k=2, inner_dim=32, dispatch="sorted")
    x = torch.randn(2, 5, 16)
    out_forward = moe(x)
    out_ref = moe.forward_loop_reference(x)
    assert torch.allclose(out_forward, out_ref, atol=1e-6)


def test_router_stats_ranges_entropy_max_load_and_json():
    torch.manual_seed(3)
    n_tokens, n_experts, top_k = 20, 4, 2
    moe = MoE(emb_dim=16, n_experts=n_experts, top_k=top_k, inner_dim=32)
    x = torch.randn(2, 10, 16)
    moe(x)
    raw = moe.last_stats
    assert raw is not None
    assert raw["tokens_per_expert"].shape == (n_experts,)
    assert torch.allclose(raw["tokens_per_expert"].sum(), torch.tensor(1.0), atol=1e-6)
    assert 0.0 <= float(raw["router_entropy"]) <= math.log(n_experts) + 1e-6
    assert float(raw["max_load"]) >= 1.0 - 1e-6
    assert torch.isfinite(raw["aux_loss"])
    converted = stats_to_json(raw)
    assert isinstance(converted["tokens_per_expert"], list)
    assert len(converted["tokens_per_expert"]) == n_experts
    assert isinstance(converted["router_entropy"], float)
    assert isinstance(converted["max_load"], float)
    assert isinstance(converted["aux_loss"], float)


def test_uniform_router_stats_and_aux_near_one():
    probs = torch.full((64, 4), 0.25)
    top_idx = torch.stack(
        [torch.arange(64) % 4, (torch.arange(64) + 1) % 4], dim=1
    )
    stats = compute_router_stats(probs, top_idx, 4)
    assert torch.allclose(stats["tokens_per_expert"], torch.full((4,), 0.25), atol=1e-6)
    assert torch.allclose(
        stats["router_entropy"], torch.tensor(math.log(4)), atol=1e-5
    )
    assert torch.allclose(stats["max_load"], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(
        load_balancing_loss(probs, top_idx, 4), torch.tensor(1.0), atol=1e-5
    )


def test_collect_stats_false_leaves_last_stats_none():
    moe = MoE(emb_dim=16, n_experts=4, top_k=2, inner_dim=32, collect_stats=False)
    moe(torch.randn(2, 4, 16))
    assert moe.last_stats is None
    assert moe.last_aux_loss is not None


def test_dispatch_sorted_direct_helper_matches_loop():
    torch.manual_seed(4)
    moe = MoE(emb_dim=16, n_experts=4, top_k=2, inner_dim=32)
    x = torch.randn(2, 5, 16)
    flat = x.reshape(-1, 16)
    top_probs, top_idx, _ = moe.router(flat)
    out_helper = dispatch_sorted(flat, top_idx, top_probs, moe.experts, 4)
    out_loop = moe._dispatch_loop(flat, top_idx, top_probs)
    assert torch.allclose(out_helper, out_loop, atol=1e-6)