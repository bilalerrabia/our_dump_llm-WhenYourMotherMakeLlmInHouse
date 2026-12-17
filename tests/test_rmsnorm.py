"""RMSNorm tests: scale-only formula, default model norm, ablation flag."""

import torch

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.layers import LayerNorm, RMSNorm, make_norm
from src.LLM_arch.model import GPTModel
from src.train import build_config, parse_args


def test_rmsnorm_matches_reference_formula():
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.scale.copy_(torch.randn(16))
    x = torch.randn(2, 5, 16)

    expected = norm.scale * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(norm(x), expected, atol=1e-7, rtol=1e-6)


def test_rmsnorm_is_scale_only():
    norm = RMSNorm(8)
    assert [name for name, _ in norm.named_parameters()] == ["scale"]
    assert not hasattr(norm, "shift")
    assert torch.equal(norm.scale, torch.ones(8))


def test_make_norm_selects_implementation():
    assert isinstance(make_norm(8, "rmsnorm"), RMSNorm)
    assert isinstance(make_norm(8, "layernorm"), LayerNorm)
    try:
        make_norm(8, "other")
    except ValueError:
        pass
    else:
        raise AssertionError("make_norm should reject unknown norm_type")


def test_default_model_uses_rmsnorm_and_layernorm_ablation_counts():
    cfg = GPTConfig()
    assert cfg.norm_type == "rmsnorm"
    model = GPTModel(cfg)
    assert isinstance(model.final_norm, RMSNorm)
    assert isinstance(model.trf_blocks[0].norm1, RMSNorm)
    assert isinstance(model.trf_blocks[0].norm2, RMSNorm)
    assert all("shift" not in name for name, _ in model.named_parameters())

    ln_cfg = GPTConfig(norm_type="layernorm")
    ln_model = GPTModel(ln_cfg)
    assert isinstance(ln_model.final_norm, LayerNorm)
    assert sum(p.numel() for p in ln_model.parameters()) > sum(
        p.numel() for p in model.parameters()
    )


def test_norm_cli_flag_propagates_and_validates():
    args = parse_args(["--norm", "layernorm", "--attn", "gqa", "--n-kv-heads", "3"])
    cfg = build_config(args, vocab_size=64)
    assert cfg.norm_type == "layernorm"

    args_default = parse_args(["--attn", "gqa", "--n-kv-heads", "3"])
    assert build_config(args_default, vocab_size=64).norm_type == "rmsnorm"
