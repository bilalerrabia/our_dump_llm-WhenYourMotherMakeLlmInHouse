"""Modern mini-GPT package: RoPE, GQA, MoE, training harness."""

from .config import GPTConfig
from .model import GPTModel, active_param_count, kv_cache_bytes, param_count

__all__ = [
    "GPTConfig",
    "GPTModel",
    "active_param_count",
    "kv_cache_bytes",
    "param_count",
]