"""Sparse mixture-of-experts feed-forward layer.

Routing: a linear gate scores every expert per token; the top-k experts are
kept and their gate probabilities renormalized. Each token's output is the
weighted sum of its selected experts.

Load balancing: Switch-Transformer auxiliary loss
    aux = n_experts * sum_i (f_i * P_i)
where f_i is the fraction of assignments going to expert i and P_i is the
mean gate probability for expert i. Uniform routing gives aux == 1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import FeedForward


class Router(nn.Module):
    """Top-k token router."""

    def __init__(self, emb_dim: int, n_experts: int, top_k: int):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must be in [1, n_experts]")
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(emb_dim, n_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (top-k weights, top-k indices, full softmax probabilities)."""
        probs = F.softmax(self.gate(x), dim=-1)  # (N, E)
        top_probs, top_idx = torch.topk(probs, self.top_k, dim=-1)  # (N, k)
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return top_probs, top_idx, probs


def load_balancing_loss(
    probs: torch.Tensor, top_idx: torch.Tensor, n_experts: int
) -> torch.Tensor:
    """Switch-style auxiliary loss (differentiable through the gate)."""
    n_tokens = probs.size(0)
    assignments = torch.zeros(n_experts, device=probs.device, dtype=probs.dtype)
    for slot in range(top_idx.size(1)):
        counts = torch.bincount(top_idx[:, slot], minlength=n_experts)
        assignments = assignments + counts.to(probs.dtype)

    f = assignments / (n_tokens * top_idx.size(1))
    p = probs.mean(dim=0)
    return n_experts * torch.sum(f * p)


class MoE(nn.Module):
    """Top-k mixture of feed-forward experts with a load-balancing loss."""

    def __init__(self, emb_dim: int, n_experts: int, top_k: int, inner_dim: int | None = None):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = Router(emb_dim, n_experts, top_k)
        self.experts = nn.ModuleList(
            [FeedForward(emb_dim, inner_dim) for _ in range(n_experts)]
        )
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n_tokens, emb_dim = x.shape
        flat = x.reshape(-1, emb_dim)

        top_probs, top_idx, all_probs = self.router(flat)
        out = torch.zeros_like(flat)

        for slot in range(self.top_k):
            expert_ids = top_idx[:, slot]
            weights = top_probs[:, slot]
            for expert_id in range(self.n_experts):
                mask = expert_ids == expert_id
                if not bool(mask.any()):
                    continue
                token_idx = mask.nonzero(as_tuple=True)[0]
                expert_out = self.experts[expert_id](flat.index_select(0, token_idx))
                gate = weights.index_select(0, token_idx).unsqueeze(-1)
                out = out.index_add(0, token_idx, expert_out * gate)

        self.last_aux_loss = load_balancing_loss(all_probs, top_idx, self.n_experts)
        return out.reshape(batch, n_tokens, emb_dim)