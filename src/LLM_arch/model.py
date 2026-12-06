"""GPT model with configurable attention, positional encoding and FFN/MoE."""

import torch
import torch.nn as nn

from .attention import Attention
from .config import GPTConfig
from .layers import FeedForward, LayerNorm
from .moe import MoE
from .rope import RotaryEmbedding


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with residual connections."""

    def __init__(self, cfg: GPTConfig, rope: RotaryEmbedding | None = None):
        super().__init__()
        self.att = Attention(
            d_in=cfg.emb_dim,
            d_out=cfg.emb_dim,
            context_length=cfg.context_length,
            dropout=cfg.drop_rate,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            qkv_bias=cfg.qkv_bias,
            rope=rope,
        )
        if cfg.is_moe:
            self.ff = MoE(
                emb_dim=cfg.emb_dim,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                inner_dim=cfg.expert_inner_dim,
            )
        else:
            self.ff = FeedForward(cfg.emb_dim, cfg.expert_inner_dim)
        self.norm1 = LayerNorm(cfg.emb_dim)
        self.norm2 = LayerNorm(cfg.emb_dim)
        self.drop_shortcut = nn.Dropout(cfg.drop_rate)

    def forward(self, x: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, position_offset)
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
        self.pos_emb = (
            nn.Embedding(cfg.context_length, cfg.emb_dim)
            if cfg.pos_encoding == "learned"
            else None
        )
        self.rope = (
            RotaryEmbedding(cfg.head_dim, cfg.context_length, cfg.rope_base)
            if cfg.pos_encoding == "rope"
            else None
        )
        self.drop_emb = nn.Dropout(cfg.drop_rate)

        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg, self.rope) for _ in range(cfg.n_layers)]
        )
        self.final_norm = LayerNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        self.last_aux_loss: torch.Tensor | None = None

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, in_idx: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        batch, n_tokens = in_idx.shape
        if position_offset + n_tokens > self.cfg.context_length:
            raise ValueError(
                f"positions [{position_offset}, {position_offset + n_tokens}) "
                f"exceed context_length {self.cfg.context_length}"
            )

        x = self.tok_emb(in_idx)
        if self.pos_emb is not None:
            positions = torch.arange(
                position_offset, position_offset + n_tokens, device=in_idx.device
            )
            x = x + self.pos_emb(positions)

        x = self.drop_emb(x)

        aux_total: torch.Tensor | None = None
        for block in self.trf_blocks:
            x = block(x, position_offset)
            if isinstance(block.ff, MoE):
                aux = block.ff.last_aux_loss
                if aux is not None:
                    aux_total = aux if aux_total is None else aux_total + aux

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
    """Key+value cache size for `seq_len` tokens across all layers (fp32)."""
    cfg = model.cfg
    per_layer = 2 * seq_len * cfg.n_kv_heads * cfg.head_dim * bytes_per_value
    return per_layer * cfg.n_layers