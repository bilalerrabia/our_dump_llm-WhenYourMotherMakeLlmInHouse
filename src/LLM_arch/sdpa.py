"""Scaled dot-product attention wrapper with manual reference and fallbacks.

``sdpa_attention`` returns the attention output in ``(B, H, T, Ev)`` layout.
``kernel="manual"`` is the explicit reference implementation (softmax + causal
mask + dropout); ``kernel="sdpa"`` uses
``F.scaled_dot_product_attention`` and only falls back when the target PyTorch
does not support a shape combination:

- GQA: try ``enable_gqa=True`` with ``n_kv`` heads (no repeat materialization);
  on failure repeat_interleave K/V only as a fallback.
- MLA: try the native ``E_qk != E_v`` call; on failure pad V with zeros to the
  QK head dim, call SDPA, and slice the first ``E_v`` dims (mathematically
  identical).

The chosen path is stored in ``LAST_BACKEND`` and mirrored onto attention
modules as ``last_backend`` for logging.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LAST_BACKEND = "unset"


def _manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool,
    dropout_p: float,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    n_q = q.size(-2)
    n_k = k.size(-2)
    if q.size(1) != k.size(1):
        group = q.size(1) // k.size(1)
        if group * k.size(1) != q.size(1):
            raise ValueError("q heads must be a multiple of k heads")
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if attn_mask is not None:
        scores = scores + attn_mask
    if is_causal:
        mask = torch.ones(n_q, n_k, dtype=torch.bool, device=q.device).triu(
            diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        weights = F.dropout(weights, p=dropout_p, training=True)
    return weights @ v


def _call_sdpa(
    q, k, v, *, is_causal, dropout_p, enable_gqa, attn_mask=None
):
    kwargs = {
        "is_causal": bool(is_causal) and attn_mask is None,
        "dropout_p": dropout_p,
    }
    if attn_mask is not None:
        kwargs["attn_mask"] = attn_mask
    if enable_gqa:
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    dropout_p: float = 0.0,
    enable_gqa: bool = False,
    kernel: str = "sdpa",
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute attention for MHA/GQA/MLA; records the backend in LAST_BACKEND."""
    global LAST_BACKEND
    if kernel == "manual":
        LAST_BACKEND = "manual"
        return _manual_attention(
            q, k, v, is_causal=is_causal, dropout_p=dropout_p, attn_mask=attn_mask
        )
    if kernel != "sdpa":
        raise ValueError(f"unknown attention kernel {kernel!r}; use sdpa or manual")

    q_heads, k_heads = q.size(1), k.size(1)
    gqa_needed = q_heads != k_heads
    need_gqa = gqa_needed or bool(enable_gqa and gqa_needed)
    v_dim = v.size(-1)
    qk_dim = q.size(-1)

    if gqa_needed:
        try:
            out = _call_sdpa(
                q,
                k,
                v,
                is_causal=is_causal,
                dropout_p=dropout_p,
                enable_gqa=True,
                attn_mask=attn_mask,
            )
            LAST_BACKEND = "sdpa_enable_gqa"
            return out
        except (TypeError, RuntimeError):
            pass
        group = q_heads // k_heads
        k_rep = k.repeat_interleave(group, dim=1)
        v_rep = v.repeat_interleave(group, dim=1)
        try:
            out = _call_sdpa(
                q,
                k_rep,
                v_rep,
                is_causal=is_causal,
                dropout_p=dropout_p,
                enable_gqa=False,
                attn_mask=attn_mask,
            )
            LAST_BACKEND = "sdpa_gqa_repeat_fallback"
            return out
        except RuntimeError:
            LAST_BACKEND = "manual_fallback"
            return _manual_attention(
                q, k, v, is_causal=is_causal, dropout_p=dropout_p, attn_mask=attn_mask
            )

    # MHA/MLA: native call first.
    try:
        out = _call_sdpa(
            q,
            k,
            v,
            is_causal=is_causal,
            dropout_p=dropout_p,
            enable_gqa=False,
            attn_mask=attn_mask,
        )
        LAST_BACKEND = "sdpa"
        return out
    except (TypeError, RuntimeError):
        if v_dim != qk_dim:
            pad = qk_dim - v_dim
            if pad < 0:
                raise
            v_padded = F.pad(v, (0, pad))
            try:
                out = _call_sdpa(
                    q,
                    k,
                    v_padded,
                    is_causal=is_causal,
                    dropout_p=dropout_p,
                    enable_gqa=False,
                    attn_mask=attn_mask,
                )
                LAST_BACKEND = "sdpa_pad_v_fallback"
                return out[..., :v_dim]
            except RuntimeError:
                pass
        LAST_BACKEND = "manual_fallback"
        return _manual_attention(
            q, k, v, is_causal=is_causal, dropout_p=dropout_p, attn_mask=attn_mask
        )