"""Stage 4A tests: Colab sweep launcher and notebook structure."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from colab.sweep import (
    MAIN_PRESET,
    SWEEP_PRESETS,
    build_run_plan,
    build_train_command,
    is_run_complete,
    main_run_specs,
    parse_args,
    parse_spec,
    run_name,
    sweep_run_specs,
    sweep,
)
from src.data_format import FORMAT_VERSION, atomic_write_json, write_shard

ROOT = Path(__file__).resolve().parent.parent


def _manifest(root: Path, shard_length=600, val_length=200, vocab=64):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    train = rng.integers(0, vocab, size=shard_length)
    val = rng.integers(0, vocab, size=val_length)
    train[::83] = vocab - 1
    train_meta = write_shard(str(root / "train_0000.bin"), train, "uint16")
    val_meta = write_shard(str(root / "val.bin"), val, "uint16")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "vocab_size": vocab,
        "eos_token_id": vocab - 1,
        "tokenizer": "hf",
        "tokenizer_hash": "b" * 64,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": 123,
        "shard_tokens": shard_length,
        "target_train_tokens": shard_length,
        "target_val_tokens": val_length,
        "train_tokens": shard_length,
        "val_tokens": val_length,
        "shards": [{"path": "train_0000.bin", **train_meta}],
        "val_shard": {"path": "val.bin", **val_meta},
        "status": "complete",
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "d0",
            "train_tokens": shard_length,
            "val_tokens": val_length,
        },
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    path = root / "manifest.json"
    atomic_write_json(str(path), manifest)
    return str(path)


def test_run_specs_are_data_with_main_and_sweep_tables():
    mains = main_run_specs()
    assert mains == [
        "moe:mha_ref:mha:123",
        f"moe:{MAIN_PRESET}:gqa:123",
        f"moe:{MAIN_PRESET}:mla:123",
    ]
    sweep_specs = sweep_run_specs()
    assert len(sweep_specs) == len(SWEEP_PRESETS) * 2 * 2 == 12
    assert {parse_spec(s)["preset"] for s in sweep_specs} == set(SWEEP_PRESETS)
    assert {parse_spec(s)["variant"] for s in sweep_specs} == {"gqa", "mla"}
    assert {parse_spec(s)["seed"] for s in sweep_specs} == {123, 456}
    # Extra seeds expand the main table.
    assert len(main_run_specs(seeds=(123, 456))) == 6
    with pytest.raises(ValueError):
        parse_spec("moe:gqa2_mla224:gqa")
    with pytest.raises(ValueError):
        parse_spec("moe:bad:mha:123")
    with pytest.raises(ValueError):
        parse_spec("moe:mha_ref:gqa:123")
    plan = build_run_plan(runs=None, include_sweep=True)
    assert len(plan) == 3 + 12
    assert all(e["total_tokens"] == 2_600_000_000 for e in plan[:3])
    assert all(e["total_tokens"] == 200_000_000 for e in plan[3:])


def test_train_commands_identical_hyperparameters_across_main_runs(tmp_path):
    matching = {
        "rows": [
            {"model_type": "moe", "variant": "mha", "preset": "mha_ref", "expert_inner_dim": 2216},
            {"model_type": "moe", "variant": "gqa", "preset": "gqa2_mla224", "expert_inner_dim": 712},
            {"model_type": "moe", "variant": "mla", "preset": "gqa2_mla224", "expert_inner_dim": 712},
        ]
    }
    config = {
        "data_manifest": str(tmp_path / "manifest.json"),
        "matching": matching,
        "vocab_size": 8192,
        "target_params": 133_700_000,
        "expert_inner_dim": None,
        "tiny_experts": None,
        "context_length": 512,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 21,
        "micro_batch": 8,
        "grad_accum": 32,
        "global_batch_tokens": 131072,
        "lr": 3e-4,
        "lr_min_frac": 0.1,
        "weight_decay": 0.1,
        "eval_every": 500,
        "eval_batches": 64,
        "log_every": 20,
        "precision": "fp16",
        "device": "cuda",
        "save_every_min": 15.0,
        "sync_max_gb": 3.7,
        "kv_lora_rank_override": None,
        "qk_rope_head_dim_override": None,
    }
    commands = {}
    for spec in main_run_specs():
        entry = parse_spec(spec)
        entry["total_tokens"] = 2_600_000_000
        commands[spec] = build_train_command(
            entry,
            config,
            run_dir="/content/work/runs/" + run_name(entry),
            sync_dir="/content/drive/MyDrive/our_llm/runs/" + run_name(entry),
            total_tokens=entry["total_tokens"],
        )

    def to_flags(cmd):
        flags = {}
        i = 0
        while i < len(cmd):
            token = cmd[i]
            if token.startswith("--"):
                if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                    flags[token] = cmd[i + 1]
                    i += 2
                else:
                    flags[token] = True
                    i += 1
            else:
                i += 1
        return flags

    parsed = {spec: to_flags(cmd) for spec, cmd in commands.items()}
    shared_keys = set.intersection(*(set(f) for f in parsed.values()))
    attention_keys = {
        "--attn", "--n-kv-heads", "--kv-lora-rank", "--qk-rope-head-dim",
        "--run-dir", "--sync-dir", "--expert-inner-dim", "--out",
    }
    for key in shared_keys - attention_keys:
        values = {f[key] for f in parsed.values()}
        assert len(values) == 1, (key, values)
    assert parsed["moe:mha_ref:mha:123"]["--attn"] == "mha"
    assert "--n-kv-heads" not in parsed["moe:mha_ref:mha:123"]
    gqa = parsed[f"moe:{MAIN_PRESET}:gqa:123"]
    assert gqa["--attn"] == "gqa" and gqa["--n-kv-heads"] == "2"
    mla = parsed[f"moe:{MAIN_PRESET}:mla:123"]
    assert mla["--attn"] == "mla"
    assert mla["--kv-lora-rank"] == "224" and mla["--qk-rope-head-dim"] == "32"
    assert parsed["moe:mha_ref:mha:123"]["--resume"] == "auto"
    assert parsed["moe:mha_ref:mha:123"]["--total-tokens"] == "2600000000"
    assert parsed["moe:mha_ref:mha:123"]["--data-seed"] == "123"
    assert parsed["moe:mha_ref:mha:123"]["--seed"] == "123"
    assert parsed["moe:mha_ref:mha:123"]["--expert-inner-dim"] == "2216"
    assert gqa["--expert-inner-dim"] == "712"


def test_sweep_skips_complete_runs_and_dry_run_lists_commands(tmp_path):
    work = tmp_path / "work"
    drive = tmp_path / "drive"
    complete_dir = drive / "runs" / "moe_mha_mha_ref_s123"
    complete_dir.mkdir(parents=True)
    (complete_dir / "summary.json").write_text(json.dumps({"status": "complete"}))
    assert is_run_complete(None, str(complete_dir))
    assert not is_run_complete(str(tmp_path / "missing"), None)

    payload = sweep(
        parse_args(
            [
                "--runs", "moe:mha_ref:mha:123,moe:gqa2_mla224:mla:123",
                "--work-dir", str(work),
                "--drive-root", str(drive),
                "--data-manifest", str(tmp_path / "manifest.json"),
                "--expert-inner-dim", "32",
                "--dry-run",
            ]
        )
    )
    statuses = {r["run"]: r["status"] for r in payload["runs"]}
    assert statuses == {
        "moe_mha_mha_ref_s123": "skipped_complete",
        "moe_mla_gqa2_mla224_s123": "dry_run",
    }
    cmd = payload["runs"][1]["command"]
    assert "--resume" in cmd and cmd[cmd.index("--resume") + 1] == "auto"
    assert "--sync-dir" in cmd
    assert (work / "sweep_summary.json").is_file()


def test_sweep_cpu_tiny_runs_then_skips_on_rerun(tmp_path):
    manifest = _manifest(tmp_path / "data")
    work = tmp_path / "work"
    drive = tmp_path / "drive"
    argv = [
        "--runs", "moe:mha_ref:mha:123,moe:gqa2_mla224:mla:123",
        "--work-dir", str(work),
        "--drive-root", str(drive),
        "--data-manifest", manifest,
        "--total-tokens", "32",
        "--context-length", "8",
        "--emb-dim", "32",
        "--n-heads", "4",
        "--n-layers", "1",
        "--micro-batch", "2",
        "--grad-accum", "1",
        "--global-batch-tokens", "0",
        "--expert-inner-dim", "32",
        "--tiny-experts", "2", "1",
        "--kv-lora-rank-override", "8",
        "--qk-rope-head-dim-override", "4",
        "--precision", "fp32",
        "--device", "cpu",
        "--eval-every", "2",
        "--eval-batches", "1",
        "--log-every", "1",
        "--save-every-min", "0",
    ]
    payload = sweep(parse_args(argv))
    assert [r["status"] for r in payload["runs"]] == ["complete", "complete"]
    for row in payload["runs"]:
        sync_dir = Path(row["sync_dir"])
        summary = json.loads((sync_dir / "summary.json").read_text())
        assert summary["status"] == "complete"
        assert summary["tokens_seen"] == 32
        assert (sync_dir / "checkpoints" / "best.pt").exists()
        assert (sync_dir / "metrics.jsonl").exists()
    before = {
        row["run"]: Path(row["sync_dir"]).joinpath("summary.json").read_text()
        for row in payload["runs"]
    }
    payload2 = sweep(parse_args(argv))
    assert [r["status"] for r in payload2["runs"]] == [
        "skipped_complete", "skipped_complete"
    ]
    for row in payload2["runs"]:
        assert Path(row["sync_dir"]).joinpath("summary.json").read_text() == before[row["run"]]


def test_notebook_is_valid_and_contains_required_cells():
    nb = json.loads((ROOT / "colab" / "run.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    sources = ["".join(c["source"]) for c in code_cells]
    joined = "\n".join(sources)
    for needle in (
        "REPO_URL",
        "BRANCH",
        "drive.mount",
        "requirements-colab.txt",
        "git\", \"checkout",
        "src.sharded_data",
        "colab\" / \"sweep.py",
        "src.status",
        "src.bench_infer",
        "src.compare",
    ):
        assert needle in joined, needle
    assert "AUTO-RESUME" in "\n".join(
        "".join(c["source"]) for c in cells
    )
    assert "pip install torch" not in joined and "uv " not in joined
    # Every code cell parses as Python.
    for source in sources:
        ast.parse(source)
    # No hardcoded Drive path outside the config cell.
    config_cell = sources[0]
    assert "/content/drive/MyDrive/our_llm" in config_cell
    for source in sources[1:]:
        assert "/content/drive/MyDrive/our_llm" not in source