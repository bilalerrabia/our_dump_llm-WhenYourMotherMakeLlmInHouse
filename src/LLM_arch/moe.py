"""Sparse mixture-of-experts feed-forward layer.

Routing: a linear gate scores every expert per token; the top-k experts are
kept and their gate probabilities renormalized. Each token's output is the
weighted sum of its selected experts.

Load balancing: Switch-Transformer auxiliary loss
    aux = n_experts * sum_i (f_i * P_i)
where f_i is the fraction of assignments going to expert i and P_i is the
mean gate probability for expert i. Uniform routing gives aux == 1.

Dispatch defaults to sorted-by-expert with one host sync per layer
(``counts.tolist()``); ``forward_loop_reference`` keeps the original nested
loop for equivalence tests.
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
    """Switch-style auxiliary loss (differentiable through the gate, fp32)."""
    probs_f = probs.float()
    n_tokens = probs_f.size(0)
    assignments = torch.bincount(
        top_idx.reshape(-1), minlength=n_experts
    ).to(probs_f.dtype)
    f = assignments / (n_tokens * top_idx.size(1))
    p = probs_f.mean(dim=0)
    return n_experts * torch.sum(f * p)


def compute_router_stats(
    all_probs: torch.Tensor, top_idx: torch.Tensor, n_experts: int
) -> dict:
    """Per-layer routing stats as tensors (no host sync here).

    ``tokens_per_expert`` is the fraction of assignments per expert,
    ``router_entropy`` is the mean per-token gate entropy, ``max_load`` is the
    busiest expert's assignment count divided by the uniform expectation
    (1.0 = perfectly balanced).
    """
    probs = all_probs.float()
    n_tokens = probs.size(0)
    k = top_idx.size(1)
    counts = torch.bincount(top_idx.reshape(-1), minlength=n_experts).float()
    tokens_per_expert = counts / (n_tokens * k)
    entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1).mean()
    uniform = (n_tokens * k) / float(n_experts)
    max_load = counts.max() / max(uniform, 1e-9)
    return {
        "tokens_per_expert": tokens_per_expert.detach(),
        "router_entropy": entropy.detach(),
        "max_load": max_load.detach(),
    }


def stats_to_json(stats: dict) -> dict:
    """Convert tensors in one layer's stats to plain JSON values (once/eval)."""
    row = {}
    if "layer" in stats:
        row["layer"] = int(stats["layer"])
    tpe = stats["tokens_per_expert"]
    if isinstance(tpe, torch.Tensor):
        row["tokens_per_expert"] = [float(v) for v in tpe.detach().float().cpu().tolist()]
    else:
        row["tokens_per_expert"] = [float(v) for v in tpe]
    for key in ("router_entropy", "max_load", "aux_loss"):
        if key in stats:
            value = stats[key]
            if isinstance(value, torch.Tensor):
                value = float(value.detach().float().cpu().item())
            row[key] = float(value)
    return row


def dispatch_sorted(
    flat_x: torch.Tensor,
    top_idx: torch.Tensor,
    top_probs: torch.Tensor,
    experts: nn.ModuleList,
    n_experts: int,
) -> torch.Tensor:
    """Sorted-by-expert dispatch with at most one host sync per layer."""
    n_tokens = flat_x.size(0)
    top_k = top_idx.size(1)
    expert_ids = top_idx.reshape(-1)
    gates = top_probs.reshape(-1)
    token_ids = torch.arange(n_tokens, device=flat_x.device).repeat_interleave(top_k)
    order = torch.argsort(expert_ids, stable=True)
    counts = torch.bincount(expert_ids, minlength=n_experts)
    # Exactly one device->host transfer in this function.
    counts_list = counts.tolist()
    out = torch.zeros_like(flat_x)
    start = 0
    for expert_id, count in enumerate(counts_list):
        if count <= 0:
            continue
        end = start + count
        sel = order[start:end]
        tok = token_ids[sel]
        expert_out = experts[expert_id](flat_x.index_select(0, tok))
        gate = gates.index_select(0, sel).unsqueeze(-1)
        out.index_add_(0, tok, expert_out * gate)
        start = end
    return out


class MoE(nn.Module):
    """Top-k mixture of feed-forward experts with a load-balancing loss."""

    def __init__(
        self,
        emb_dim: int,
        n_experts: int,
        top_k: int,
        inner_dim: int | None = None,
        dispatch: str = "sorted",
        collect_stats: bool = True,
    ):
        super().__init__()
        if dispatch not in {"sorted", "loop"}:
            raise ValueError(f"unknown MoE dispatch {dispatch!r}")
        self.n_experts = n_experts
        self.top_k = top_k
        self.dispatch = dispatch
        self.collect_stats = collect_stats
        self.router = Router(emb_dim, n_experts, top_k)
        self.experts = nn.ModuleList(
            [FeedForward(emb_dim, inner_dim) for _ in range(n_experts)]
        )
        self.last_aux_loss: torch.Tensor | None = None
        self.last_stats: dict | None = None

    def _dispatch_loop(
        self,
        flat: torch.Tensor,
        top_idx: torch.Tensor,
        top_probs: torch.Tensor,
    ) -> torch.Tensor:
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
        return out

    def _finish(self, all_probs, top_idx):
        self.last_aux_loss = load_balancing_loss(
            all_probs, top_idx, self.n_experts
        )
        if self.collect_stats:
            stats = compute_router_stats(all_probs, top_idx, self.n_experts)
            stats["aux_loss"] = self.last_aux_loss.detach()
            self.last_stats = stats
        else:
            self.last_stats = None

    def forward_loop_reference(self, x: torch.Tensor) -> torch.Tensor:
        """Original nested-loop dispatch (reference for equivalence tests)."""
        batch, n_tokens, emb_dim = x.shape
        flat = x.reshape(-1, emb_dim)
        top_probs, top_idx, all_probs = self.router(flat)
        out = self._dispatch_loop(flat, top_idx, top_probs)
        self._finish(all_probs, top_idx)
        return out.reshape(batch, n_tokens, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n_tokens, emb_dim = x.shape
        flat = x.reshape(-1, emb_dim)
        top_probs, top_idx, all_probs = self.router(flat)
        if self.dispatch == "sorted":
            out = dispatch_sorted(
                flat, top_idx, top_probs, self.experts, self.n_experts
            )
        else:
            out = self._dispatch_loop(flat, top_idx, top_probs)
        self._finish(all_probs, top_idx)
        return out.reshape(batch, n_tokens, emb_dim)