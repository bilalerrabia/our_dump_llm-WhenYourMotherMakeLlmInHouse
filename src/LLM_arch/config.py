"""Configuration for the mini-GPT."""

from dataclasses import asdict, dataclass


@dataclass
class GPTConfig:
    """Hyper-parameters for GPTModel.

    The attention variant is derived from ``n_kv_heads``:
      n_kv_heads == n_heads -> "mha" (plain multi-head attention)
      n_kv_heads <  n_heads -> "gqa" (grouped-query attention)
    ``attn_impl="mla"`` switches to multi-head latent attention, where the KV
    side is compressed to ``kv_lora_rank`` dims plus a decoupled rotary key of
    ``qk_rope_head_dim`` dims. Both default to None and are derived in
    ``__post_init__`` (``emb_dim // 4`` and half a head, even).
    """

    vocab_size: int = 1256
    context_length: int = 128
    emb_dim: int = 768
    n_heads: int = 12
    n_kv_heads: int = 3
    n_layers: int = 21
    drop_rate: float = 0.1
    norm_type: str = "rmsnorm"  # "rmsnorm" | "layernorm"
    qkv_bias: bool = False
    pos_encoding: str = "rope"  # "learned" | "rope"
    rope_base: float = 10_000.0
    attn_impl: str = "gqa"  # "mha" | "gqa" | "mla"
    kv_lora_rank: int | None = None  # MLA latent width
    qk_rope_head_dim: int | None = None  # MLA decoupled rope slice
    n_experts: int = 1
    top_k: int = 1
    aux_loss_coef: float = 0.01
    expert_inner_dim: int | None = 3120
    capacity_factor: float | None = None

    def __post_init__(self) -> None:
        if self.attn_impl not in {"mha", "gqa", "mla"}:
            raise ValueError(f"unknown attn_impl: {self.attn_impl!r}")
        if self.emb_dim % self.n_heads != 0:
            raise ValueError("emb_dim must be divisible by n_heads")
        if self.attn_impl != "mla" and (
            self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads != 0
        ):
            raise ValueError("n_heads must be divisible by n_kv_heads (>= 1)")
        if self.attn_impl == "mha" and self.n_kv_heads != self.n_heads:
            raise ValueError("attn_impl='mha' requires n_kv_heads == n_heads")
        if self.attn_impl == "gqa" and self.n_kv_heads == self.n_heads:
            self.attn_impl = "mha"  # GQA with one group is plain MHA

        if self.norm_type not in {"rmsnorm", "layernorm"}:
            raise ValueError(f"unknown norm_type: {self.norm_type!r}")

        if self.pos_encoding not in {"learned", "rope"}:
            raise ValueError(f"unknown pos_encoding: {self.pos_encoding!r}")
        if self.pos_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError("RoPE needs an even head_dim")

        # MLA widths: derive defaults first so to_dict() is always concrete.
        if self.kv_lora_rank is None:
            self.kv_lora_rank = max(1, self.emb_dim // 4)
        if self.qk_rope_head_dim is None:
            half_head = self.head_dim // 2
            self.qk_rope_head_dim = half_head - half_head % 2

        if self.attn_impl == "mla":
            if self.kv_lora_rank < 1:
                raise ValueError("kv_lora_rank must be >= 1")
            if self.qk_rope_head_dim % 2 != 0:
                raise ValueError("qk_rope_head_dim must be even (RoPE pairs dims)")
            if not 0 <= self.qk_rope_head_dim < self.head_dim:
                raise ValueError(
                    "qk_rope_head_dim must be < head_dim, leaving >= 1 non-rope dim"
                )
            if self.pos_encoding == "rope" and self.qk_rope_head_dim == 0:
                raise ValueError(
                    "attn_impl='mla' with rope needs qk_rope_head_dim >= 2"
                )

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