"""Inference KV cache for MHA/GQA and MLA (separate from the training path).

Only post-RoPE K/V at ``n_kv`` heads are stored for MHA/GQA (never the repeated
K/V), and only the compressed latent ``c_kv`` plus the shared post-RoPE key
``k_pe`` for MLA. Tensors are stored in a configurable cache dtype and cast to
the compute dtype on read. Storage grows exactly with the number of cached
tokens (reallocated with ``torch.cat`` on append) so ``nbytes()`` is the
measured sum of tensor storage and equals the per-token formula.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

DTYPE_NAMES = {"fp32": torch.float32, "fp16": torch.float16, "float32": torch.float32, "float16": torch.float16}


def resolve_dtype(dtype) -> torch.dtype:
    if isinstance(dtype, str):
        try:
            return DTYPE_NAMES[dtype]
        except KeyError as exc:
            raise ValueError(f"unknown cache dtype {dtype!r}") from exc
    return dtype


@dataclass
class LayerCache:
    """One layer's cached tensors: (k, v) for MHA/GQA or (c_kv, k_pe) for MLA."""

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    c_kv: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    length: int = 0
    dtype: torch.dtype = torch.float32
    max_seq_len: int | None = None

    def tensors(self) -> list[torch.Tensor]:
        return [t for t in (self.k, self.v, self.c_kv, self.k_pe) if t is not None]

    def nbytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self.tensors()))

    def reset(self) -> None:
        self.k = None
        self.v = None
        self.c_kv = None
        self.k_pe = None
        self.length = 0


@dataclass
class KVCache:
    """Per-batch KV cache across all layers."""

    cfg: object
    batch_size: int
    max_seq_len: int
    dtype: torch.dtype = torch.float32
    device: object | None = None
    layers: list[LayerCache] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.dtype = resolve_dtype(self.dtype)
        self.max_seq_len = int(self.max_seq_len)
        self.batch_size = int(self.batch_size)
        if self.max_seq_len < 1 or self.batch_size < 1:
            raise ValueError("batch_size and max_seq_len must be >= 1")
        if not self.layers:
            self.layers = [
                LayerCache(dtype=self.dtype, max_seq_len=self.max_seq_len)
                for _ in range(int(self.cfg.n_layers))
            ]

    def layer(self, index: int) -> LayerCache:
        return self.layers[index]

    def nbytes(self) -> int:
        """Measured cache bytes (sum of the stored tensors' storage)."""
        return int(sum(layer.nbytes() for layer in self.layers))

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()

    @property
    def length(self) -> int:
        return max((layer.length for layer in self.layers), default=0)


def causal_mask_for(
    n_q: int,
    n_k: int,
    position_offset: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[bool, torch.Tensor | None]:
    """Return ``(use_is_causal, additive_mask)`` for queries at ``position_offset``.

    Cached keys occupy absolute positions ``0..n_k-1``; query ``i`` is at
    absolute position ``position_offset + i`` and may attend keys ``<=`` that.
    Returns ``(True, None)`` when an equal-length offset-0 prefill can use
    SDPA's native causal flag, and ``(False, None)`` for a single query at the
    last cached position.
    """
    if position_offset == 0 and n_q == n_k:
        return True, None
    if n_q == 1 and position_offset == n_k - 1:
        return False, None
    query_pos = torch.arange(
        position_offset, position_offset + n_q, device=device
    ).unsqueeze(1)
    key_pos = torch.arange(n_k, device=device).unsqueeze(0)
    allowed = key_pos <= query_pos
    mask = torch.zeros((n_q, n_k), dtype=dtype, device=device)
    mask.masked_fill_(~allowed, float("-inf"))
    return False, mask


def append_cache_tensor(
    cache: LayerCache,
    attr: str,
    tensor: torch.Tensor,
    *,
    dim: int,
    n_tokens: int,
) -> torch.Tensor:
    """Append ``tensor`` to ``cache.<attr>`` along ``dim`` and return cached copy."""
    current = cache.tensors()
    if current and tensor.size(0) != current[0].size(0):
        raise ValueError(
            f"cache batch size {current[0].size(0)} != input batch {tensor.size(0)}"
        )
    if cache.max_seq_len is not None and cache.length + n_tokens > cache.max_seq_len:
        raise ValueError(
            f"cache length {cache.length + n_tokens} exceeds max_seq_len "
            f"{cache.max_seq_len}"
        )
    stored = tensor.to(cache.dtype).detach().contiguous()
    existing = getattr(cache, attr)
    if existing is None:
        setattr(cache, attr, stored)
    else:
        setattr(cache, attr, torch.cat([existing, stored], dim=dim).contiguous())
    return getattr(cache, attr)