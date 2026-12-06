"""Shared transformer layers: LayerNorm, GELU, FeedForward."""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer normalization (pre-norm in the transformer block)."""

    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Tanh approximation of GELU, as used by GPT-2."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0
            + torch.tanh(
                torch.sqrt(torch.tensor(2.0 / torch.pi, dtype=x.dtype, device=x.device))
                * (x + 0.044715 * torch.pow(x, 3))
            )
        )


class FeedForward(nn.Module):
    """Position-wise feed-forward network (dense expert)."""

    def __init__(self, emb_dim: int, inner_dim: int | None = None):
        super().__init__()
        inner_dim = inner_dim or 4 * emb_dim
        self.net = nn.Sequential(
            nn.Linear(emb_dim, inner_dim),
            GELU(),
            nn.Linear(inner_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)