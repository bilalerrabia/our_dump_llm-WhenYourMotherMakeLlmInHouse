"""Stage 4B tests: CPU inference benchmark schema/CLI and cache accounting."""

import json
import math
from pathlib import Path

import torch

from src.LLM_arch.cache import KVCache
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel
from src.bench_infer import bench_one, main as bench_main, parse_args, run_benchmark


def _tiny_cfg(attn_impl="gqa", n_kv_heads=2, mla=False):
    kw = dict(
        vocab_size=64,
        context_length=16,
        emb_dim=32,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        n_layers=2,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl=attn_impl,
        expert_inner_dim=32,
        rope_max_len=64,
    )
    if mla:
        kw.update(kv_lora_rank=8, qk_rope_head_dim=4)
    return GPTConfig(**kw)


def test_bench_one_schema_and_measured_cache_bytes_formula():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = GPTModel(cfg).eval()
    prompt_len, decode_tokens, batch = 6, 3, 1
    for cache_dtype, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        cache = KVCache(
            cfg, batch, prompt_len + decode_tokens, dtype=dtype
        )
        row = bench_one(
            model,
            cache,
            prompt_len,
            decode_tokens,
            batch,
            torch.device("cpu"),
            warmup=0,
            cache_dtype=cache_dtype,
        )
        for key in (
            "context_length", "batch_size", "decode_tokens", "prefill_s",
            "prefill_tok_s", "decode_s", "decode_tok_s",
            "peak_memory_allocated_bytes", "peak_memory_reserved_bytes",
            "cache_bytes", "cache_elements_per_token_per_layer", "cache_dtype",
            "oom", "error", "timestamp",
        ):
            assert key in row, key
        assert row["oom"] is False and row["error"] is None
        assert row["prefill_s"] >= 0 and row["decode_s"] >= 0
        assert row["prefill_tok_s"] > 0 and row["decode_tok_s"] > 0
        per_layer = sum(b.att.cache_values_per_token() for b in model.trf_blocks)
        assert row["cache_bytes"] == per_layer * prompt_len * batch * (
            2 if dtype == torch.float16 else 4
        )
        assert row["cache_elements_per_token_per_layer"] == 2 * 2 * 8  # gqa n_kv=2 * hd 8 * 2
        assert row["cache_bytes"] == row["cache_bytes_formula"]
        # Cache still holds the full prompt+decode sequence after the run.
        assert cache.length == prompt_len + decode_tokens
        assert row["cache_bytes_total"] == per_layer * (prompt_len + decode_tokens) * batch * (
            2 if dtype == torch.float16 else 4
        )


def test_bench_one_mla_absorbed_matches_naive_timing_schema():
    torch.manual_seed(0)
    cfg = _tiny_cfg(attn_impl="mla", n_kv_heads=None, mla=True)
    model = GPTModel(cfg).eval()
    for absorbed in (False, True):
        cache = KVCache(cfg, 1, 8, dtype=torch.float32)
        row = bench_one(
            model, cache, 4, 2, 1, torch.device("cpu"), warmup=0,
            absorbed=absorbed, cache_dtype="fp32",
        )
        assert row["absorbed"] is absorbed
        assert row["cache_bytes"] == (8 + 4) * 2 * 4 * 4  # values, layers, batch, bytes


def test_bench_infer_cli_cpu_tiny_multiple_presets(tmp_path):
    out = tmp_path / "bench.json"
    payload = bench_main(
        [
            "--preset", "none",
            "--variant", "mla",
            "--contexts", "4,6",
            "--batch-sizes", "1",
            "--decode-tokens", "2",
            "--dtype", "fp32",
            "--cache-dtype", "fp32",
            "--mla-decode-mode", "both",
            "--warmup", "0",
            "--device", "cpu",
            "--vocab-size", "64",
            "--context-length", "16",
            "--emb-dim", "32",
            "--n-heads", "4",
            "--n-layers", "2",
            "--n-experts", "1",
            "--top-k", "1",
            "--expert-inner-dim", "32",
            "--kv-lora-rank", "8",
            "--qk-rope-head-dim", "4",
            "--rope-max-len", "32",
            "--out", str(out),
        ]
    )
    assert out.is_file()
    data = json.loads(out.read_text())
    assert data["rows"] and len(data["rows"]) == 4  # 2 contexts x 2 decode modes
    assert {row["mla_decode_mode"] for row in data["rows"]} == {"naive", "absorbed"}
    assert {row["context_length"] for row in data["rows"]} == {4, 6}
    for row in data["rows"]:
        assert row["oom"] is False
        assert row["cache_bytes"] == row["cache_bytes_formula"]
        assert row["cache_elements_per_token_per_layer"] == 12
        assert row["torch_version"] == torch.__version__


def test_oom_is_caught_per_row_and_run_continues(tmp_path, monkeypatch):
    import src.bench_infer as bench_mod

    calls = {"n": 0}

    def fake_bench_one(model, cache, prompt_len, decode_tokens, batch_size, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory (simulated)")
        return {
            "context_length": prompt_len,
            "batch_size": batch_size,
            "decode_tokens": decode_tokens,
            "absorbed": kw.get("absorbed", False),
            "prefill_s": 0.01, "prefill_tok_s": 100.0,
            "decode_s": 0.01, "decode_tok_s": 10.0,
            "peak_memory_allocated_bytes": 0,
            "peak_memory_reserved_bytes": 0,
            "cache_bytes": 0, "cache_bytes_total": 0,
            "cache_bytes_formula": 0,
            "cache_elements_per_token_per_layer": 0,
            "cache_values_per_token_all_layers": 0,
            "cache_dtype": "fp32", "model_dtype": "fp32", "n_layers": 1,
            "oom": False, "error": None, "timestamp": "t",
        }

    monkeypatch.setattr(bench_mod, "bench_one", fake_bench_one)
    args = parse_args(
        [
            "--preset", "none", "--variant", "gqa", "--n-kv-heads", "2",
            "--contexts", "4,8", "--batch-sizes", "1", "--decode-tokens", "1",
            "--dtype", "fp32", "--cache-dtype", "fp32", "--warmup", "0",
            "--device", "cpu", "--vocab-size", "64", "--context-length", "16",
            "--emb-dim", "32", "--n-heads", "4", "--n-layers", "1",
            "--n-experts", "1", "--top-k", "1", "--expert-inner-dim", "16",
            "--rope-max-len", "16", "--out", str(tmp_path / "o.json"),
        ]
    )
    payload = bench_mod.run_benchmark(args)
    assert len(payload["rows"]) == 2
    assert payload["rows"][0]["oom"] is True
    assert "out of memory" in payload["rows"][0]["error"]
    assert payload["rows"][1]["oom"] is False


def test_bench_infer_presets_list_and_matching_json(tmp_path):
    matching = {
        "rows": [
            {"model_type": "moe", "variant": "gqa", "preset": "gqa2_mla224", "expert_inner_dim": 32},
            {"model_type": "moe", "variant": "mla", "preset": "gqa2_mla224", "expert_inner_dim": 32},
        ]
    }
    matching_path = tmp_path / "matching.json"
    matching_path.write_text(json.dumps(matching))
    payload = bench_main(
        [
            "--presets", "gqa2_mla224:gqa,gqa2_mla224:mla",
            "--matching-json", str(matching_path),
            "--contexts", "4",
            "--batch-sizes", "1",
            "--decode-tokens", "1",
            "--dtype", "fp32",
            "--cache-dtype", "fp32",
            "--mla-decode-mode", "naive",
            "--warmup", "0",
            "--device", "cpu",
            "--vocab-size", "64",
            "--context-length", "16",
            "--emb-dim", "32",
            "--n-heads", "4",
            "--n-layers", "1",
            # matching supplies expert_inner_dim 32
            "--n-experts", "2",
            "--top-k", "1",
            "--kv-lora-rank", "8",
            "--qk-rope-head-dim", "4",
            "--rope-max-len", "32",
            "--out", str(tmp_path / "b2.json"),
        ]
    )
    rows = payload["rows"]
    assert len(rows) == 2
    assert {row["variant"] for row in rows} == {"gqa", "mla"}
    assert all(not row["oom"] for row in rows)
    gqa = [r for r in rows if r["variant"] == "gqa"][0]
    assert gqa["cache_elements_per_token_per_layer"] == 2 * 2 * 8
    assert gqa["cache_bytes"] == gqa["cache_bytes_formula"]
    assert parse_args([]).out == "results/infer_bench.json"
    assert parse_args([]).preset == "none"