"""Rotary position embeddings (RoPE), Su et al. 2021.

RoPE rotates each (q, k) pair inside attention by an angle proportional to
the token position. The dot product of a rotated query at position m and a
rotated key at position n then depends only on the relative distance m - n.

Layout: the head dimension is split into two halves; dimension i is paired
with i + head_dim/2 (the GPT-NeoX / Llama ``rotate_half`` convention).
"""

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension by halves: (x1, x2) -> (-x2, x1)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Precomputed cos/sin tables for rotary position embeddings."""

    inv_freq: torch.Tensor
    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE needs an even head_dim")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        # One frequency per 2-D subspace: 1 / base^(2i/d)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_tables(max_seq_len)

    def _build_tables(self, length: int) -> None:
        positions = torch.arange(length, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)  # (T, d/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, d)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def ensure_len(self, n: int) -> None:
        """Extend the cos/sin tables for inference beyond the training context."""
        n = int(n)
        if n <= self.max_seq_len:
            return
        self._build_tables(n)
        self.max_seq_len = n

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate q and k of shape (batch, heads, tokens, head_dim)."""
        n_tokens = q.size(-2)
        if position_offset < 0 or position_offset + n_tokens > self.max_seq_len:
            raise ValueError(
                f"positions [{position_offset}, {position_offset + n_tokens}) "
                f"exceed the RoPE cache ({self.max_seq_len})"
            )

        cos = self.cos_cached[position_offset : position_offset + n_tokens]
        sin = self.sin_cached[position_offset : position_offset + n_tokens]
        cos = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
        sin = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)

        q_rot = q * cos + rotate_half(q) * sin
        k_rot = k * cos + rotate_half(k) * sin
        return q_rot, k_rot