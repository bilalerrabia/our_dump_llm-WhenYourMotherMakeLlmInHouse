"""GPT model with configurable attention, positional encoding and FFN/MoE."""

import torch
import torch.nn as nn

from .attention import Attention
from .cache import KVCache
from .config import GPTConfig
from .layers import FeedForward, make_norm
from .mla import MultiHeadLatentAttention
from .moe import MoE
from .rope import RotaryEmbedding


def build_attention(
    cfg: GPTConfig, rope: RotaryEmbedding | None
) -> Attention | MultiHeadLatentAttention:
    """Pick the attention module for ``cfg.attn_impl``; one class per structure."""
    if cfg.attn_impl == "mla":
        assert cfg.kv_lora_rank is not None and cfg.qk_rope_head_dim is not None, (
            "MLA widths are derived in GPTConfig.__post_init__"
        )
        return MultiHeadLatentAttention(
            d_in=cfg.emb_dim,
            d_out=cfg.emb_dim,
            context_length=cfg.context_length,
            dropout=cfg.drop_rate,
            n_heads=cfg.n_heads,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            qkv_bias=cfg.qkv_bias,
            rope=rope,
            kv_norm=cfg.mla_kv_norm,
            attn_kernel=cfg.attn_kernel,
        )
    return Attention(
        d_in=cfg.emb_dim,
        d_out=cfg.emb_dim,
        context_length=cfg.context_length,
        dropout=cfg.drop_rate,
        n_heads=cfg.n_heads,
        n_kv_heads=cfg.n_kv_heads,
        qkv_bias=cfg.qkv_bias,
        rope=rope,
        attn_kernel=cfg.attn_kernel,
    )


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with residual connections."""

    def __init__(self, cfg: GPTConfig, rope: RotaryEmbedding | None = None):
        super().__init__()
        self.att: Attention | MultiHeadLatentAttention = build_attention(cfg, rope)
        if cfg.is_moe:
            self.ff = MoE(
                emb_dim=cfg.emb_dim,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                inner_dim=cfg.expert_inner_dim,
                dispatch=cfg.moe_dispatch,
                collect_stats=cfg.expert_stats,
            )
        else:
            self.ff = FeedForward(cfg.emb_dim, cfg.expert_inner_dim)
        self.norm1 = make_norm(cfg.emb_dim, cfg.norm_type)
        self.norm2 = make_norm(cfg.emb_dim, cfg.norm_type)
        self.drop_shortcut = nn.Dropout(cfg.drop_rate)

    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0,
        cache=None,
        absorbed: bool = False,
    ) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.att(
            x, position_offset, cache=cache, absorbed=absorbed
        )
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    """Decoder-only GPT with a switchable modern component stack."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        # MLA rotates only its decoupled slice; MHA/GQA rotate the whole head.
        self.rope_dim = (
            (cfg.qk_rope_head_dim or 0) if cfg.attn_impl == "mla" else cfg.head_dim
        )
        self.max_seq_len = max(
            cfg.context_length, cfg.rope_max_len or 0
        )
        self.pos_emb = (
            nn.Embedding(cfg.context_length, cfg.emb_dim)
            if cfg.pos_encoding == "learned"
            else None
        )
        self.rope = (
            RotaryEmbedding(self.rope_dim, self.max_seq_len, cfg.rope_base)
            if cfg.pos_encoding == "rope" and self.rope_dim > 0
            else None
        )
        self.drop_emb = nn.Dropout(cfg.drop_rate)

        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg, self.rope) for _ in range(cfg.n_layers)]
        )
        self.final_norm = make_norm(cfg.emb_dim, cfg.norm_type)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        self.last_aux_loss: torch.Tensor | None = None
        self.last_attn_backends: list[str] = []
        self.last_moe_stats: list[dict] | None = None

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        in_idx: torch.Tensor,
        position_offset: int = 0,
        cache: KVCache | None = None,
        use_cache: bool = False,
        absorbed: bool = False,
    ) -> torch.Tensor:
        batch, n_tokens = in_idx.shape
        if use_cache and cache is None:
            cache = KVCache(
                self.cfg,
                batch,
                self.max_seq_len,
                dtype=torch.float32,
                device=in_idx.device,
            )
        if self.pos_emb is not None and position_offset + n_tokens > self.cfg.context_length:
            raise ValueError(
                f"positions [{position_offset}, {position_offset + n_tokens}) "
                f"exceed context_length {self.cfg.context_length}"
            )
        if position_offset + n_tokens > self.max_seq_len:
            raise ValueError(
                f"positions [{position_offset}, {position_offset + n_tokens}) "
                f"exceed context_length {self.cfg.context_length} "
                f"(inference rope_max_len {self.max_seq_len})"
            )

        x = self.tok_emb(in_idx)
        if self.pos_emb is not None:
            positions = torch.arange(
                position_offset, position_offset + n_tokens, device=in_idx.device
            )
            x = x + self.pos_emb(positions)

        x = self.drop_emb(x)

        aux_total: torch.Tensor | None = None
        moe_stats: list[dict] = []
        backends: list[str] = []
        for layer_idx, block in enumerate(self.trf_blocks):
            layer_cache = cache.layer(layer_idx) if cache is not None else None
            x = block(
                x, position_offset, cache=layer_cache, absorbed=absorbed
            )
            backends.append(getattr(block.att, "last_backend", "unset"))
            if isinstance(block.ff, MoE):
                aux = block.ff.last_aux_loss
                if aux is not None:
                    aux_total = aux if aux_total is None else aux_total + aux
                if block.ff.last_stats is not None:
                    moe_stats.append({"layer": layer_idx, **block.ff.last_stats})

        self.last_attn_backends = backends
        self.last_moe_stats = moe_stats if moe_stats else None
        if aux_total is not None:
            self.last_aux_loss = aux_total / len(self.trf_blocks)
        else:
            self.last_aux_loss = None

        x = self.final_norm(x)
        return self.out_head(x)


def param_count(model: nn.Module) -> int:
    """Total number of parameters (all of them, including inactive experts)."""
    return sum(p.numel() for p in model.parameters())


def active_param_count(model: nn.Module) -> int:
    """Parameters touched by one token: top_k/n_experts of each MoE's experts."""
    active = param_count(model)
    for module in model.modules():
        if isinstance(module, MoE):
            expert_params = sum(p.numel() for p in module.experts.parameters())
            active -= expert_params * (1.0 - module.top_k / module.n_experts)
    return int(active)


def kv_cache_bytes(model: GPTModel, seq_len: int, bytes_per_value: int = 4) -> int:
    """KV-cache size for `seq_len` tokens across all layers (fp32 by default).

    Uses each attention module's own per-token footprint, so MLA is counted as
    ``kv_lora_rank + qk_rope_head_dim`` and GQA as ``2 * n_kv_heads * head_dim``.
    """
    per_layer = sum(
        seq_len * block.att.cache_values_per_token() * bytes_per_value
        for block in model.trf_blocks
    )
    return int(per_layer)