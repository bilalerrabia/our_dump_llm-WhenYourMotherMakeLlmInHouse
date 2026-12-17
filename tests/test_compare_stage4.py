"""Stage 4B tests: aggregation tables, LaTeX and vector PDF figures."""

import json
from pathlib import Path

from src import compare


def _summary(name, *, attn="gqa", n_kv=2, rank=None, rope=None, seed=123,
             val=1.0, tokens=1000, experts=None, model_type="moe", cache_elems=None):
    cfg = {
        "attempt_note": "test",
        "vocab_size": 64,
        "context_length": 8,
        "emb_dim": 32,
        "n_heads": 4,
        "n_kv_heads": n_kv if attn != "mla" else None,
        "n_layers": 2,
        "drop_rate": 0.0,
        "pos_encoding": "rope",
        "attn_impl": attn,
        "attn_kernel": "sdpa",
        "kv_lora_rank": rank,
        "qk_rope_head_dim": rope,
        "mla_kv_norm": False,
        "n_experts": 2 if model_type == "moe" else 1,
        "top_k": 1 if model_type == "moe" else 1,
        "aux_loss_coef": 0.01,
        "expert_inner_dim": 32,
        "moe_dispatch": "sorted",
        "expert_stats": True,
        "rope_max_len": None,
    }
    return {
        "config": cfg,
        "total_params": 100000,
        "active_params": 80000,
        "cache_elements_per_token_per_layer": cache_elems,
        "final_val_loss": val,
        "tokens_seen": tokens,
        "planned_tokens": tokens,
        "steps": 10,
        "eval_every": 5,
        "status": "complete",
        "seed": seed,
        "elapsed_train_s": 2.0,
        "tokens_per_s": 500.0,
        "kv_cache_bytes_at_context": 4096,
        "micro_batch": 2,
        "grad_accum": 1,
    }


def _write_run(root: Path, name: str, summary: dict, evals: list[dict],
               expert_stats: list[dict] | None = None):
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary))
    rows = []
    for step, tokens, val in evals:
        row = {
            "type": "eval",
            "step": step,
            "tokens_seen": tokens,
            "val_loss": val,
            "expert_stats": expert_stats,
        }
        rows.append(json.dumps(row))
    (run_dir / "metrics.jsonl").write_text("\n".join(rows) + "\n")


def test_load_summaries_markdown_latex_and_pdfs(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    expert_stats = [
        {
            "layer": 0,
            "tokens_per_expert": [0.6, 0.4],
            "router_entropy": 0.6,
            "max_load": 1.2,
            "aux_loss": 1.05,
        },
        {
            "layer": 1,
            "tokens_per_expert": [0.5, 0.5],
            "router_entropy": 0.69,
            "max_load": 1.0,
            "aux_loss": 1.0,
        },
    ]
    # GQA / MLA matched cache width with two seeds each (error bars), plus MHA.
    for seed, val in ((123, 1.10), (456, 1.20)):
        _write_run(
            results, f"moe_gqa_gqa2_mla224_s{seed}",
            _summary("gqa", attn="gqa", n_kv=2, seed=seed, val=val, tokens=1000),
            [(5, 500, val + 0.1), (10, 1000, val)],
            expert_stats,
        )
        _write_run(
            results, f"moe_mla_gqa2_mla224_s{seed}",
            _summary("mla", attn="mla", rank=8, rope=4, seed=seed, val=val - 0.02, tokens=1000),
            [(5, 500, val), (10, 1000, val - 0.02)],
            expert_stats,
        )
        _write_run(
            results, f"moe_mha_mha_ref_s{seed}",
            _summary("mha", attn="mha", n_kv=4, seed=seed, val=val + 0.05, tokens=1000),
            [(5, 500, val + 0.15), (10, 1000, val + 0.05)],
        )
    # Also a gqa1 config (different x) without repeated seeds.
    _write_run(
        results, "moe_gqa_gqa1_mla96_s123",
        _summary("gqa", attn="gqa", n_kv=1, seed=123, val=1.15, tokens=1000),
        [(10, 1000, 1.15)],
        expert_stats,
    )
    infer_path = results / "infer_bench.json"
    infer_rows = []
    for variant, absorbed in (("mha", False), ("gqa", False), ("mla", False), ("mla", True)):
        for context in (16, 32, 64):
            infer_rows.append(
                {
                    "preset": "mha_ref" if variant == "mha" else "gqa2_mla224",
                    "variant": variant,
                    "absorbed": absorbed,
                    "context_length": context,
                    "batch_size": 1,
                    "decode_tokens": 4,
                    "decode_tok_s": 1000.0 / (context ** 0.5),
                    "peak_memory_allocated_bytes": context * 1024 * 10 * (2 if absorbed else 1),
                    "oom": False,
                }
            )
    infer_rows.append({"variant": "mla", "context_length": 8192, "oom": True, "error": "oom"})
    infer_path.write_text(json.dumps({"rows": infer_rows}))

    entries = compare.load_summaries(str(results))
    assert len(entries) == 7

    out_md = tmp_path / "out" / "summary.md"
    out_tex = tmp_path / "out" / "summary.tex"
    out_dir = tmp_path / "out" / "figures"
    compare.main(
        [
            "--results-dir", str(results),
            "--infer-json", str(infer_path),
            "--out-md", str(out_md),
            "--out-tex", str(out_tex),
            "--out-dir", str(out_dir),
        ]
    )
    md = out_md.read_text()
    assert "# Run comparison" in md
    assert "moe_gqa_gqa2_mla224_s123" in md
    assert "cache elems/tok/layer" in md
    assert "val loss (nats)" in md
    assert "loss_vs_cache.pdf" in md
    tex = out_tex.read_text()
    assert "\\begin{tabular}" in tex and "\\toprule" in tex
    assert "moe\\_gqa\\_gqa2\\_mla224\\_s123" in tex
    for name in ("loss_vs_cache.pdf", "loss_vs_tokens.pdf",
                 "infer_speed_memory.pdf", "expert_load.pdf"):
        fig = out_dir / name
        assert fig.is_file() and fig.stat().st_size > 1000
        assert fig.read_bytes().startswith(b"%PDF")

    # --out-pdf writes the loss-vs-cache figure at the explicit path.
    custom_pdf = tmp_path / "loss_vs_cache.pdf"
    out2 = tmp_path / "out2"
    compare.main(
        [
            "--results-dir", str(results),
            "--infer-json", str(infer_path),
            "--out-md", str(out2 / "summary.md"),
            "--out-tex", str(out2 / "summary.tex"),
            "--out-dir", str(out2 / "figs"),
            "--out-pdf", str(custom_pdf),
        ]
    )
    assert custom_pdf.read_bytes().startswith(b"%PDF")

    # Placeholders are still valid PDFs when data is missing.
    empty = tmp_path / "empty.pdf"
    assert compare.plot_loss_vs_cache_pdf([], str(empty)).endswith("empty.pdf")
    assert empty.read_bytes().startswith(b"%PDF")
    assert compare.plot_infer_pdf([], str(tmp_path / "noinfer.pdf"))
    assert compare.plot_expert_load_pdf(entries[:1], str(tmp_path / "noexp.pdf"))
    assert compare.plot_loss_vs_tokens_pdf(
        [{"run": "x", "variant": "gqa", "final_val_loss": None}],
        str(tmp_path / "notok.pdf"),
    )


def test_legacy_flat_results_still_supported(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    legacy = {
        "config": {
            "pos_encoding": "rope", "attn_impl": "gqa", "n_kv_heads": 2,
            "n_experts": 4, "top_k": 2,
        },
        "final_val_loss": 5.915,
        "total_params": 990000,
        "active_params": 642000,
        "tokens_per_s": 5100.0,
        "kv_cache_bytes_at_context": 98304,
        "steps": 200,
        "micro_batch": 8,
        "grad_accum": 1,
        "seed": 123,
    }
    (results / "old_row.json").write_text(json.dumps(legacy))
    rows = compare.load_rows(str(results))
    assert len(rows) == 1 and rows[0]["kv"] == 2
    entries = compare.load_summaries(str(results))
    assert entries[0]["variant"] == "gqa"
    assert entries[0]["final_val_loss"] == 5.915
    compare.main(
        [
            "--results-dir", str(results),
            "--infer-json", str(tmp_path / "missing.json"),
            "--out-md", str(tmp_path / "summary.md"),
            "--out-tex", str(tmp_path / "summary.tex"),
            "--out-dir", str(tmp_path / "figs"),
        ]
    )
    assert "old_row" in (tmp_path / "summary.md").read_text()
    assert "old\\_row" in (tmp_path / "summary.tex").read_text()


def test_run_table_has_expected_columns_and_sorting(tmp_path):
    headers, rows = compare._run_table_rows(
        [
            {"run": "b", "model_type": "moe", "variant": "gqa", "seed": 1,
             "total_params": 1e6, "active_params": 5e5, "cache_elements": 256,
             "tokens_seen": 1000, "final_val_loss": 2.0, "tokens_per_s": 10.0,
             "status": "complete"},
            {"run": "a", "model_type": "dense", "variant": "mha", "seed": None,
             "total_params": None, "active_params": None, "cache_elements": 1536,
             "tokens_seen": 500, "final_val_loss": 1.0, "tokens_per_s": None,
             "status": "complete"},
        ]
    )
    assert headers[0] == "run" and "cache elems/tok/layer" in headers
    assert [r[0] for r in rows] == ["a", "b"]  # sorted by validation loss
    assert rows[0][3] == "--"  # missing seed