"""Causal self-attention with optional grouped-query attention and RoPE.

One class covers the three variants:
  n_kv_heads == n_heads  -> multi-head attention (MHA)
  n_kv_heads <  n_heads  -> grouped-query attention (GQA)
  n_kv_heads == 1        -> multi-query attention (MQA)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RotaryEmbedding


class Attention(nn.Module):
    """Causal attention with non-square key/value projections (GQA)."""

    mask: torch.Tensor

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        n_heads: int,
        n_kv_heads: int | None = None,
        qkv_bias: bool = False,
        rope: RotaryEmbedding | None = None,
    ):
        super().__init__()
        if d_out % n_heads != 0:
            raise ValueError("d_out must be divisible by n_heads")

        self.d_out = d_out
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.group_size = self.n_heads // self.n_kv_heads
        self.head_dim = d_out // n_heads
        self.rope = rope

        # Queries keep one head per attention head; keys/values are shared
        # across each group of `group_size` query heads.
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, self.n_kv_heads * self.head_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("mask", causal_mask, persistent=False)

    def cache_values_per_token(self) -> int:
        """Key+value values cached per token: one k and one v per KV head dim."""
        return 2 * self.n_kv_heads * self.head_dim

    def forward(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        batch, n_tokens, _ = x.shape
        if n_tokens > self.mask.size(0):
            raise ValueError(
                f"sequence length {n_tokens} exceeds context_length {self.mask.size(0)}"
            )

        # (B, T, d_out) -> (B, heads, T, head_dim)
        q = self.W_query(x).view(batch, n_tokens, self.n_heads, self.head_dim)
        k = self.W_key(x).view(batch, n_tokens, self.n_kv_heads, self.head_dim)
        v = self.W_value(x).view(batch, n_tokens, self.n_kv_heads, self.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k, position_offset)

        # Broadcast each KV head to the query heads that share it.
        if self.n_kv_heads != self.n_heads:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_scores = attn_scores.masked_fill(
            self.mask[:n_tokens, :n_tokens], float("-inf")
        )

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = (attn_weights @ v).transpose(1, 2).contiguous()
        context = context.view(batch, n_tokens, self.d_out)
        return self.out_proj(context)