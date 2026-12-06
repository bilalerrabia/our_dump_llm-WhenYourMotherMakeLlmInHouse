"""Configuration for the mini-GPT."""

from dataclasses import asdict, dataclass


@dataclass
class GPTConfig:
    """Hyper-parameters for GPTModel.

    The attention variant is derived from ``n_kv_heads``:
      n_kv_heads == n_heads -> "mha" (plain multi-head attention)
      n_kv_heads <  n_heads -> "gqa" (grouped-query attention)
    ``attn_impl="mla"`` is reserved for the latent-attention phase.
    """

    vocab_size: int = 1256
    context_length: int = 128
    emb_dim: int = 768
    n_heads: int = 12
    n_kv_heads: int = 3
    n_layers: int = 21
    drop_rate: float = 0.1
    qkv_bias: bool = False
    pos_encoding: str = "rope"  # "learned" | "rope"
    rope_base: float = 10_000.0
    attn_impl: str = "gqa"  # "mha" | "gqa" | "mla"
    n_experts: int = 1
    top_k: int = 1
    aux_loss_coef: float = 0.01
    expert_inner_dim: int | None = 3120
    capacity_factor: float | None = None

    def __post_init__(self) -> None:
        if self.attn_impl not in {"mha", "gqa", "mla"}:
            raise ValueError(f"unknown attn_impl: {self.attn_impl!r}")
        if self.attn_impl == "mla":
            raise NotImplementedError("MLA is phase 5; not implemented yet")
        if self.emb_dim % self.n_heads != 0:
            raise ValueError("emb_dim must be divisible by n_heads")
        if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads (>= 1)")
        if self.attn_impl == "mha" and self.n_kv_heads != self.n_heads:
            raise ValueError("attn_impl='mha' requires n_kv_heads == n_heads")
        if self.attn_impl == "gqa" and self.n_kv_heads == self.n_heads:
            self.attn_impl = "mha"  # GQA with one group is plain MHA

        if self.pos_encoding not in {"learned", "rope"}:
            raise ValueError(f"unknown pos_encoding: {self.pos_encoding!r}")
        if self.pos_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError("RoPE needs an even head_dim")

        if self.n_experts < 1:
            raise ValueError("n_experts must be >= 1")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must be in [1, n_experts]")
        if self.expert_inner_dim is not None and self.expert_inner_dim < 1:
            raise ValueError("expert_inner_dim must be >= 1")
        if self.capacity_factor is not None and self.capacity_factor <= 0:
            raise ValueError("capacity_factor must be > 0")

    @property
    def head_dim(self) -> int:
        return self.emb_dim // self.n_heads

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GPTConfig":
        return cls(**data)