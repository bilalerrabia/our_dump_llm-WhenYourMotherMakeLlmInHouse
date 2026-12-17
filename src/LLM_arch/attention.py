"""Causal self-attention with optional grouped-query attention and RoPE.

One class covers the three variants:
  n_kv_heads == n_heads  -> multi-head attention (MHA)
  n_kv_heads <  n_heads  -> grouped-query attention (GQA)
  n_kv_heads == 1        -> multi-query attention (MQA)

The non-cache forward path is the frozen training forward. The optional cache
path (separate branch, used only for inference) stores post-RoPE K/V at the
``n_kv`` heads (never the repeated K/V).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import sdpa as sdpa_ops
from .cache import append_cache_tensor, causal_mask_for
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
        attn_kernel: str = "sdpa",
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
        if attn_kernel not in {"sdpa", "manual"}:
            raise ValueError(f"unknown attention kernel {attn_kernel!r}")
        self.attn_kernel = attn_kernel
        self.last_backend = "unset"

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

    def _attend_cached(
        self,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        cache,
        position_offset: int,
    ) -> torch.Tensor:
        batch, n_tokens = q.size(0), q.size(2)
        use_causal, attn_mask = causal_mask_for(
            n_tokens, cache.length + n_tokens, position_offset, q.device, q.dtype
        )
        k_cached = append_cache_tensor(
            cache, "k", k_new, dim=2, n_tokens=n_tokens
        )
        v_cached = append_cache_tensor(
            cache, "v", v_new, dim=2, n_tokens=n_tokens
        )
        cache.length += n_tokens
        k_all = k_cached.to(q.dtype)
        v_all = v_cached.to(q.dtype)
        dropout_p = self.dropout.p if self.training else 0.0
        context = sdpa_ops.sdpa_attention(
            q,
            k_all,
            v_all,
            is_causal=use_causal,
            dropout_p=dropout_p,
            enable_gqa=self.n_kv_heads != self.n_heads,
            kernel=self.attn_kernel,
            attn_mask=attn_mask,
        )
        self.last_backend = sdpa_ops.LAST_BACKEND
        return context

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
        cache=None,
        use_cache: bool = False,
        absorbed: bool = False,
    ) -> torch.Tensor:
        if cache is None and use_cache:
            raise ValueError("use_cache=True requires a layer KVCache")
        batch, n_tokens, _ = x.shape
        if cache is None and n_tokens > self.mask.size(0):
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

        if cache is not None:
            context = self._attend_cached(q, k, v, cache, position_offset)
        else:
            dropout_p = self.dropout.p if self.training else 0.0
            context = sdpa_ops.sdpa_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=dropout_p,
                enable_gqa=self.n_kv_heads != self.n_heads,
                kernel=self.attn_kernel,
            )
            self.last_backend = sdpa_ops.LAST_BACKEND
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch, n_tokens, self.d_out)
        return self.out_proj(context)