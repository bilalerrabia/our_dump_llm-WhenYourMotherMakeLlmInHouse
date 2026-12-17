"""Parameter matching script: real meta-device model search and outputs."""

import json

import pytest
import torch

from src.LLM_arch.model import GPTModel, active_param_count, param_count
from src.match_configs import (
    build_config,
    main,
    match_inner_dim,
    matching_rows,
    parse_args,
    render_markdown,
)


def _real_total(**kwargs):
    cfg = build_config(**kwargs)
    with torch.device("meta"):
        model = GPTModel(cfg)
    return param_count(model)


def test_match_inner_dim_finds_exact_inner_dim():
    common = dict(
        vocab_size=512,
        emb_dim=256,
        n_heads=4,
        n_layers=2,
        context_length=32,
    )
    for model_type in ("dense", "moe"):
        for variant, preset in (
            ("mha", "mha_ref"),
            ("gqa", "gqa2_mla224"),
            ("mla", "gqa2_mla224"),
        ):
            target = _real_total(
                model_type=model_type,
                variant=variant,
                preset=preset,
                expert_inner_dim=320,
                **common,
            )
            row = match_inner_dim(
                target_params=target,
                vocab_size=common["vocab_size"],
                model_type=model_type,
                variant=variant,
                preset=preset,
                inner_step=8,
                inner_min=64,
                inner_max=1024,
                emb_dim=common["emb_dim"],
                n_heads=common["n_heads"],
                n_layers=common["n_layers"],
                context_length=common["context_length"],
            )
            assert row["expert_inner_dim"] == 320
            assert row["total_params"] == target
            assert row["diff_params"] == 0
            assert row["within_0_5_pct"] is True
            assert row["active_params"] <= row["total_params"]
            assert row["flops_per_token_6x_active"] == 6 * row["active_params"]


def test_matching_rows_cover_sweep_and_cache_widths():
    rows = matching_rows(
        target_params=4_000_000,
        vocab_size=64,
        inner_step=8,
        inner_min=64,
        inner_max=4096,
        model_types=("dense", "moe"),
        emb_dim=768,
        n_heads=12,
        n_layers=1,
        context_length=32,
    )
    # 2 model types * (1 MHA + 4 GQA + 4 MLA)
    assert len(rows) == 18
    keys = {
        (r["model_type"], r["variant"], r["preset"]) for r in rows
    }
    assert len(keys) == 18
    for row in rows:
        assert row["cache_elements_per_token_per_layer"] in {
            128, 256, 384, 768, 1536
        }
        assert row["diff_pct"] == round(row["diff_pct"], 4)
    mla = [r for r in rows if r["variant"] == "mla"]
    assert all(r["qk_rope_head_dim"] == 32 for r in mla)


def test_matching_cli_writes_provisional_outputs(tmp_path):
    out_json = tmp_path / "matching_PROVISIONAL.json"
    out_md = tmp_path / "matching_PROVISIONAL.md"
    payload = main(
        [
            "--target-params", "4000000",
            "--vocab-size", "513",
            "--models", "dense",
            "--inner-step", "8",
            "--inner-min", "64",
            "--inner-max", "4096",
            "--emb-dim", "768",
            "--n-heads", "12",
            "--n-layers", "1",
            "--context-length", "32",
            "--provisional",
            "--out", str(out_json),
            "--out-md", str(out_md),
        ]
    )
    assert payload["status"] == "PROVISIONAL"
    assert payload["provisional"] is True
    assert payload["all_within_tolerance"] is True
    data = json.loads(out_json.read_text())
    assert data["status"] == "PROVISIONAL"
    assert data["rows"]
    md = out_md.read_text()
    assert md.startswith("# PROVISIONAL parameter matching table")
    assert "PROVISIONAL" in md


def test_matching_default_vocab_is_8192():
    args = parse_args([])
    assert args.vocab_size == 8192
    assert args.provisional is False
    with pytest.raises(SystemExit, match="provisional"):
        main(["--vocab-size", "8193", "--models", "dense"])


def test_render_markdown_marks_provisional():
    payload = {
        "status": "PROVISIONAL",
        "provisional": True,
        "vocab_size": 8193,
        "target_params": 133_700_000,
        "max_diff_pct": 0.5,
        "inner_step": 8,
        "inner_min": 64,
        "inner_max": 8192,
        "all_within_tolerance": True,
        "rows": [
            {
                "model_type": "dense",
                "variant": "gqa",
                "preset": "gqa2_mla224",
                "n_kv_heads": 2,
                "kv_lora_rank": None,
                "qk_rope_head_dim": None,
                "expert_inner_dim": 100,
                "total_params": 133_700_000,
                "active_params": 133_700_000,
                "flops_per_token_6x_active": 802_200_000,
                "cache_elements_per_token_per_layer": 256,
                "diff_params": 0,
                "diff_pct": 0.0,
                "within_0_5_pct": True,
            }
        ],
    }
    md = render_markdown(payload)
    assert "PROVISIONAL" in md
    assert "8193" in md
    assert "gqa2_mla224" in md
