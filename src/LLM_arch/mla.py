"""Multi-head latent attention (MLA), DeepSeek-V2 style.

Instead of one key and one value head per query group, MLA compresses the whole
key/value side of a token into a single latent vector and up-projects it:

    c_kv  = x @ W_dkv            # (kv_lora_rank,)  the only KV state cached
    k_nope = c_kv @ W_uk         # (n_heads * d_nope,)
    v      = c_kv @ W_uv         # (n_heads * d_nope,)

Position is carried by a *decoupled* rotary slice that is not compressed and is
shared by every head:

    k_pe = x @ W_k_rope          # (d_rope,), rotated by RoPE
    q_pe = x @ W_q_rope          # (n_heads * d_rope,), rotated by RoPE
    q_nope = x @ W_q_nope        # (n_heads * d_nope,)

q = [q_nope, q_pe] and k = [k_nope, k_pe] are concatenated per head, so each
head attends over ``d_nope + d_rope == head_dim`` dimensions, while values keep
``d_nope`` dims per head (``v_head_dim``); ``out_proj`` maps
``n_heads * v_head_dim`` back to ``d_out``. The cache holds
``kv_lora_rank + d_rope`` values per token instead of ``2 * n_heads * d_head``,
which is where the memory win comes from.

Deliberate simplifications vs DeepSeek-V2 (documented, not hidden):
  - queries are full-rank: no W_dq/W_uq query compression (the cache win is on
    the KV side, which is what MLA exists for);
  - RMSNorm on ``c_kv`` is optional (``kv_norm=True``); default off keeps the
    module exactly reducible to plain MHA when
    ``kv_lora_rank == n_heads * d_nope`` -- see test_mla.py.

Inference modes (separate methods/branches, training forward untouched):
  - naive cached decode re-expands k_nope/v from cached ``c_kv`` each step;
  - absorbed decode folds W_uk into the query and W_uv/out_proj into the output
    (``prepare_absorbed_weights`` creates views, no new parameters).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import sdpa as sdpa_ops
from .cache import append_cache_tensor, causal_mask_for
from .layers import RMSNorm
from .rope import RotaryEmbedding


class MultiHeadLatentAttention(nn.Module):
    """Causal attention over a compressed KV latent with decoupled RoPE."""

    mask: torch.Tensor

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        n_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        qkv_bias: bool = False,
        rope: RotaryEmbedding | None = None,
        kv_norm: bool = False,
        attn_kernel: str = "sdpa",
    ):
        super().__init__()
        if d_out % n_heads != 0:
            raise ValueError("d_out must be divisible by n_heads")

        self.d_out = d_out
        self.n_heads = n_heads
        self.head_dim = d_out // n_heads
        self.kv_lora_rank = kv_lora_rank
        self.rope_head_dim = qk_rope_head_dim
        self.nope_head_dim = self.head_dim - qk_rope_head_dim
        self.v_head_dim = self.nope_head_dim

        if kv_lora_rank < 1:
            raise ValueError("kv_lora_rank must be >= 1")
        if self.nope_head_dim < 1:
            raise ValueError(
                f"qk_rope_head_dim ({qk_rope_head_dim}) must be smaller than "
                f"head_dim ({self.head_dim})"
            )
        if self.rope_head_dim % 2 != 0:
            raise ValueError("qk_rope_head_dim must be even for RoPE")
        if rope is not None and rope.head_dim != self.rope_head_dim:
            raise ValueError(
                f"rope table is for {rope.head_dim} dims, "
                f"qk_rope_head_dim is {self.rope_head_dim}"
            )

        self.rope = rope
        self.kv_norm = RMSNorm(kv_lora_rank) if kv_norm else None
        if attn_kernel not in {"sdpa", "manual"}:
            raise ValueError(f"unknown attention kernel {attn_kernel!r}")
        self.attn_kernel = attn_kernel
        self.last_backend = "unset"

        # KV side: one compressed latent per token, plus a shared rope key.
        self.W_dkv = nn.Linear(d_in, kv_lora_rank, bias=qkv_bias)
        self.W_uk = nn.Linear(kv_lora_rank, n_heads * self.nope_head_dim, bias=qkv_bias)
        self.W_uv = nn.Linear(kv_lora_rank, n_heads * self.nope_head_dim, bias=qkv_bias)

        # Query side: full-rank non-positional part and rotary part.
        self.W_q_nope = nn.Linear(d_in, n_heads * self.nope_head_dim, bias=qkv_bias)
        self.W_k_rope: nn.Linear | None = None
        self.W_q_rope: nn.Linear | None = None
        if self.rope_head_dim > 0:
            self.W_k_rope = nn.Linear(d_in, self.rope_head_dim, bias=qkv_bias)
            self.W_q_rope = nn.Linear(d_in, n_heads * self.rope_head_dim, bias=qkv_bias)

        self.out_proj = nn.Linear(n_heads * self.v_head_dim, d_out)
        self.dropout = nn.Dropout(dropout)

        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("mask", causal_mask, persistent=False)

    def cache_values_per_token(self) -> int:
        """Latent plus decoupled rope key: what has to be kept per token."""
        return self.kv_lora_rank + self.rope_head_dim

    # ------------------------------------------------------------------
    # Absorbed MLA weights (views only, no new parameters/state keys)
    # ------------------------------------------------------------------
    def prepare_absorbed_weights(self) -> dict:
        """Return reshaped views for absorbed decoding.

        ``W_uk`` maps latent -> per-head nope keys; absorbing it into the query
        gives ``q_abs_h = q_nope_h @ W_uk_h`` (rank dim). ``M[d,h,r]`` folds
        ``W_uv_h`` and ``out_proj_h`` so the latent context ``z_h`` maps directly
        to the model dim when summed over heads.
        """
        H = self.n_heads
        nope = self.nope_head_dim
        rank = self.kv_lora_rank
        w_uk = self.W_uk.weight.view(H, nope, rank)
        w_uv = self.W_uv.weight.view(H, nope, rank)
        out_w = self.out_proj.weight.view(self.d_out, H, nope)
        M = torch.einsum("dhn,hnr->dhr", out_w, w_uv)
        bias_eff = self.out_proj.bias
        if self.W_uv.bias is not None:
            b_uv = self.W_uv.bias.view(H, nope)
            extra = torch.einsum("dhn,hn->d", out_w, b_uv)
            bias_eff = extra if bias_eff is None else bias_eff + extra
        b_uk = self.W_uk.bias.view(H, nope) if self.W_uk.bias is not None else None
        return {"W_uk": w_uk, "M": M, "bias": bias_eff, "b_uk": b_uk}

    # ------------------------------------------------------------------
    # Cached / absorbed helpers (inference only)
    # ------------------------------------------------------------------
    def _cached_naive_attention(self, x, position_offset, cache):
        batch, n_tokens, _ = x.shape
        c_kv = self.W_dkv(x)
        if self.kv_norm is not None:
            c_kv = self.kv_norm(c_kv)
        q_nope = self.W_q_nope(x).view(
            batch, n_tokens, self.n_heads, self.nope_head_dim
        ).transpose(1, 2)
        q_pe = k_pe_rot = None
        if self.rope_head_dim > 0:
            assert self.W_k_rope is not None and self.W_q_rope is not None
            k_pe = self.W_k_rope(x).view(batch, n_tokens, 1, self.rope_head_dim)
            q_pe = self.W_q_rope(x).view(
                batch, n_tokens, self.n_heads, self.rope_head_dim
            )
            k_pe, q_pe = k_pe.transpose(1, 2), q_pe.transpose(1, 2)
            if self.rope is not None:
                q_pe, k_pe = self.rope(q_pe, k_pe, position_offset)
            k_pe_rot = k_pe

        append_cache_tensor(cache, "c_kv", c_kv, dim=1, n_tokens=n_tokens)
        if k_pe_rot is not None:
            append_cache_tensor(
                cache, "k_pe", k_pe_rot.squeeze(1), dim=1, n_tokens=n_tokens
            )
        cache.length += n_tokens

        c_all = cache.c_kv.to(q_nope.dtype)
        total = c_all.size(1)
        k_nope = self.W_uk(c_all).view(
            batch, total, self.n_heads, self.nope_head_dim
        ).transpose(1, 2)
        v = self.W_uv(c_all).view(
            batch, total, self.n_heads, self.nope_head_dim
        ).transpose(1, 2)
        if self.rope_head_dim > 0:
            k_pe_all = cache.k_pe.to(q_nope.dtype)
            k_pe_exp = k_pe_all.unsqueeze(1).expand(
                batch, self.n_heads, total, self.rope_head_dim
            )
            q = torch.cat([q_nope, q_pe], dim=-1)
            k = torch.cat([k_nope, k_pe_exp], dim=-1)
        else:
            q, k = q_nope, k_nope

        use_causal, attn_mask = causal_mask_for(
            n_tokens, total, position_offset, q.device, q.dtype
        )
        dropout_p = self.dropout.p if self.training else 0.0
        context = sdpa_ops.sdpa_attention(
            q,
            k,
            v,
            is_causal=use_causal,
            dropout_p=dropout_p,
            enable_gqa=False,
            kernel=self.attn_kernel,
            attn_mask=attn_mask,
        )
        self.last_backend = sdpa_ops.LAST_BACKEND
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch, n_tokens, self.n_heads * self.v_head_dim)
        return self.out_proj(context)

    def _absorbed_attention(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor | None,
        c_all: torch.Tensor,
        k_pe_all: torch.Tensor | None,
        n_tokens: int,
        mask_offset: int,
    ) -> torch.Tensor:
        params = self.prepare_absorbed_weights()
        total = c_all.size(1)
        batch = q_nope.size(0)
        q_abs = torch.einsum("bhtn,hnr->bhtr", q_nope, params["W_uk"])
        scores = torch.einsum("bhtr,blr->bhtl", q_abs, c_all.to(q_nope.dtype))
        if q_pe is not None and k_pe_all is not None:
            scores = scores + torch.einsum(
                "bhtr,blr->bhtl", q_pe, k_pe_all.to(q_nope.dtype)
            )
        if params["b_uk"] is not None:
            scores = scores + torch.einsum(
                "bhtn,hn->bht", q_nope, params["b_uk"]
            ).unsqueeze(-1)
        scores = scores / math.sqrt(self.head_dim)

        use_causal, attn_mask = causal_mask_for(
            n_tokens, total, mask_offset, q_nope.device, scores.dtype
        )
        if use_causal:
            causal = torch.ones(
                n_tokens, total, dtype=torch.bool, device=scores.device
            ).triu(diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
        elif attn_mask is not None:
            scores = scores + attn_mask
        weights = torch.softmax(scores, dim=-1)
        if self.training and self.dropout.p > 0.0:
            weights = F.dropout(weights, p=self.dropout.p, training=True)
        z = torch.einsum("bhtl,blr->bhtr", weights, c_all.to(q_nope.dtype))
        out = torch.einsum("bhtr,dhr->btd", z, params["M"])
        if params["bias"] is not None:
            out = out + params["bias"]
        return out

    def _cached_absorbed_attention(self, x, position_offset, cache):
        batch, n_tokens, _ = x.shape
        c_kv = self.W_dkv(x)
        if self.kv_norm is not None:
            c_kv = self.kv_norm(c_kv)
        q_nope = self.W_q_nope(x).view(
            batch, n_tokens, self.n_heads, self.nope_head_dim
        ).transpose(1, 2)
        q_pe = k_pe_rot = None
        if self.rope_head_dim > 0:
            assert self.W_k_rope is not None and self.W_q_rope is not None
            k_pe = self.W_k_rope(x).view(batch, n_tokens, 1, self.rope_head_dim)
            q_pe = self.W_q_rope(x).view(
                batch, n_tokens, self.n_heads, self.rope_head_dim
            )
            k_pe, q_pe = k_pe.transpose(1, 2), q_pe.transpose(1, 2)
            if self.rope is not None:
                q_pe, k_pe = self.rope(q_pe, k_pe, position_offset)
            k_pe_rot = k_pe
        append_cache_tensor(cache, "c_kv", c_kv, dim=1, n_tokens=n_tokens)
        if k_pe_rot is not None:
            append_cache_tensor(
                cache, "k_pe", k_pe_rot.squeeze(1), dim=1, n_tokens=n_tokens
            )
        cache.length += n_tokens
        c_all = cache.c_kv
        k_pe_all = cache.k_pe
        return self._absorbed_attention(
            q_nope, q_pe, c_all, k_pe_all, n_tokens, position_offset
        )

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
        if cache is not None:
            if absorbed:
                return self._cached_absorbed_attention(x, position_offset, cache)
            return self._cached_naive_attention(x, position_offset, cache)

        batch, n_tokens, _ = x.shape
        if n_tokens > self.mask.size(0):
            raise ValueError(
                f"sequence length {n_tokens} exceeds context_length {self.mask.size(0)}"
            )

        if absorbed:
            # Full-sequence absorbed forward (same weights, latent attention).
            c_kv = self.W_dkv(x)
            if self.kv_norm is not None:
                c_kv = self.kv_norm(c_kv)
            q_nope = self.W_q_nope(x).view(
                batch, n_tokens, self.n_heads, self.nope_head_dim
            ).transpose(1, 2)
            q_pe = k_pe_all = None
            if self.rope_head_dim > 0:
                assert self.W_k_rope is not None and self.W_q_rope is not None
                k_pe = self.W_k_rope(x).view(
                    batch, n_tokens, 1, self.rope_head_dim
                ).transpose(1, 2)
                q_pe = self.W_q_rope(x).view(
                    batch, n_tokens, self.n_heads, self.rope_head_dim
                ).transpose(1, 2)
                if self.rope is not None:
                    q_pe, k_pe = self.rope(q_pe, k_pe, position_offset)
                k_pe_all = k_pe.squeeze(1)
            return self._absorbed_attention(
                q_nope, q_pe, c_kv, k_pe_all, n_tokens, 0
            )

        # Frozen training forward path (unchanged numerics).
        # Compressed KV latent: the only thing an inference cache would store.
        c_kv = self.W_dkv(x)  # (B, T, r)
        if self.kv_norm is not None:
            c_kv = self.kv_norm(c_kv)
        k_nope = self.W_uk(c_kv).view(
            batch, n_tokens, self.n_heads, self.nope_head_dim
        )
        v = self.W_uv(c_kv).view(batch, n_tokens, self.n_heads, self.nope_head_dim)
        q_nope = self.W_q_nope(x).view(
            batch, n_tokens, self.n_heads, self.nope_head_dim
        )
        k_nope, v, q_nope = (
            k_nope.transpose(1, 2),
            v.transpose(1, 2),
            q_nope.transpose(1, 2),
        )

        if self.rope_head_dim > 0:
            assert self.W_k_rope is not None and self.W_q_rope is not None
            k_pe = self.W_k_rope(x).view(batch, n_tokens, 1, self.rope_head_dim)
            q_pe = self.W_q_rope(x).view(
                batch, n_tokens, self.n_heads, self.rope_head_dim
            )
            k_pe, q_pe = k_pe.transpose(1, 2), q_pe.transpose(1, 2)

            if self.rope is not None:
                # Rotate only the decoupled slice; the shared key has one head.
                q_pe, k_pe = self.rope(q_pe, k_pe, position_offset)

            k_pe = k_pe.expand(batch, self.n_heads, n_tokens, self.rope_head_dim)
            q = torch.cat([q_nope, q_pe], dim=-1)
            k = torch.cat([k_nope, k_pe], dim=-1)
        else:
            q, k = q_nope, k_nope

        dropout_p = self.dropout.p if self.training else 0.0
        context = sdpa_ops.sdpa_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=dropout_p,
            enable_gqa=False,
            kernel=self.attn_kernel,
        )
        self.last_backend = sdpa_ops.LAST_BACKEND
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch, n_tokens, self.n_heads * self.v_head_dim)
        return self.out_proj(context)