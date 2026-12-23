"""Stage 7B tests: progress/log lines, status fields, cadence, launch entry point."""

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from colab import launch
from colab.sweep import parse_args as sweep_parse_args
from src import checkpoint as ckpt_ops
from src import train as train_mod
from src.data_format import FORMAT_VERSION, atomic_write_json, write_shard
from src.LLM_arch.config import GPTConfig
from src.logging_utils import JSONLLogger, read_jsonl
from src.sharded_data import ShardManifest, ShardedBatchLoader
from src.status import build_status, format_status, main as status_main
from src.train import parse_args as train_parse_args
from src.train import train_model


def _tiny_cfg():
    return GPTConfig(
        vocab_size=64,
        context_length=8,
        emb_dim=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="gqa",
        attn_kernel="sdpa",
        expert_inner_dim=32,
    )


def _make_manifest_dir(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train_tokens = rng.integers(0, 64, size=1000)
    val_tokens = rng.integers(0, 64, size=200)
    train_tokens[::97] = 63
    meta = write_shard(str(root / "train_0000.bin"), train_tokens, "uint16")
    val_meta = write_shard(str(root / "val.bin"), val_tokens, "uint16")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "vocab_size": 64,
        "eos_token_id": 63,
        "tokenizer": "hf",
        "tokenizer_hash": "a" * 64,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": 123,
        "shard_tokens": 1000,
        "target_train_tokens": 1000,
        "target_val_tokens": 200,
        "train_tokens": 1000,
        "val_tokens": 200,
        "shards": [{"path": "train_0000.bin", **meta}],
        "val_shard": {"path": "val.bin", **val_meta},
        "status": "complete",
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "d0",
            "train_tokens": 1000,
            "val_tokens": 200,
        },
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    manifest_path = root / "manifest.json"
    atomic_write_json(str(manifest_path), manifest)
    return str(manifest_path), manifest


def test_progress_bar_has_eta_tokens_rate_and_plain_log_lines(tmp_path, capsys):
    cfg = _tiny_cfg()
    data = torch.randint(0, 64, (200,))
    train_model(
        cfg,
        data[:150],
        data[150:],
        steps=4,
        micro_batch=2,
        grad_accum=1,
        lr=1e-3,
        weight_decay=0.0,
        eval_every=0,
        eval_batches=1,
        seed=0,
        device=torch.device("cpu"),
        log_every=2,
        show_progress=True,
        precision="fp32",
        run_dir=str(tmp_path / "run"),
        resume="none",
        save_every_min=0,
        save_at_end=False,
    )
    captured = capsys.readouterr()
    plain = [line for line in captured.out.splitlines() if line.startswith("[train]")]
    assert len(plain) == 2
    assert plain[0].startswith("[train] step 2/4 |")
    assert plain[1].startswith("[train] step 4/4 |")
    for line in plain:
        assert "\r" not in line
        for needle in ("loss ", "lr ", "tok/s ", "ETA ", "tokens "):
            assert needle in line
        assert re.search(r"ETA \d\d:\d\d:\d\d", line)
    assert "tokens 32/64" in plain[0]
    assert "tokens 64/64" in plain[1]

    # tqdm writes to stderr; its bar postfix carries tokens/total, tok/s and ETA.
    err = captured.err
    assert re.search(r"tokens=\d+/64", err)
    assert re.search(r"tok/s=\d", err)
    assert re.search(r"ETA=\d\d:\d\d:\d\d", err)


def test_stage7b_cli_defaults_log_every_and_checkpoint_cadence():
    args = train_parse_args([])
    assert args.log_every == 25
    assert args.save_every_min == 10.0
    assert args.keep_last == 2
    assert args.sync_keep_last == 2

    sweep_args = sweep_parse_args([])
    assert sweep_args.log_every == 25
    assert sweep_args.save_every_min == 10.0
    assert sweep_args.sync_keep_last == 2


def test_status_prints_percent_done_tokens_eta_checkpoint_time_val_loss(
    tmp_path, capsys
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    summary = {
        "status": "running",
        "planned_tokens": 1000,
        "tokens_seen": 300,
        "total_steps_scheduled": 10,
        "eval_every": 2,
        "micro_batch": 2,
        "grad_accum": 1,
        "config": {"context_length": 5},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    logger = JSONLLogger(str(run_dir / "metrics.jsonl"))
    logger.log(
        {
            "type": "eval",
            "step": 1,
            "tokens_seen": 100,
            "tokens_per_s": 10.0,
            "val_loss": 2.5,
        }
    )
    logger.log(
        {
            "type": "eval",
            "step": 2,
            "tokens_seen": 300,
            "tokens_per_s": 50.0,
            "val_loss": 2.3,
        }
    )
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    ckpt_path = ckpt_dir / "step_2.pt"
    ckpt_ops.save_checkpoint(str(ckpt_path), {"step": 2})
    os.utime(ckpt_path, (1700000000, 1700000000))
    ckpt_ops.update_latest(str(ckpt_dir), str(ckpt_path), 2)

    info = build_status(str(run_dir))
    assert info["percent_done"] == 30.0
    assert info["tokens_seen"] == 300
    assert info["total_tokens"] == 1000
    assert info["eta_s"] is not None
    assert info["last_val_loss"] == pytest.approx(2.3)
    assert info["last_checkpoint"]["time"] == "2023-11-14T22:13:20+00:00"
    assert info["last_checkpoint"]["step"] == 2

    text = format_status(info)
    assert "percent done: 30.00%" in text
    assert "tokens seen: 300 / 1,000" in text
    assert "ETA:" in text
    assert "last checkpoint time: 2023-11-14T22:13:20+00:00" in text
    assert "last val loss: 2.3" in text

    status_main(["--run-dir", str(run_dir)])
    printed = capsys.readouterr().out
    assert "percent done: 30.00%" in printed
    assert "last checkpoint time:" in printed


def test_each_saved_checkpoint_is_synced_immediately_and_pruned_to_two(tmp_path):
    manifest_path, manifest = _make_manifest_dir(tmp_path / "data")
    manifest_obj = ShardManifest.from_file(manifest_path)
    loader = ShardedBatchLoader(
        manifest_obj, context_length=8, micro_batch=2, grad_accum=1, seed=123
    )
    local = tmp_path / "local"
    sync = tmp_path / "drive"
    train_model(
        _tiny_cfg(),
        data_loader=loader,
        steps=3,
        micro_batch=2,
        grad_accum=1,
        lr=1e-3,
        weight_decay=0.0,
        eval_every=0,
        eval_batches=1,
        seed=123,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
        precision="fp32",
        run_dir=str(local),
        resume="none",
        save_every_min=1e-9,
        save_at_end=True,
        keep_last=2,
        manifest_hash=manifest_obj.manifest_hash,
        tokenizer_hash=manifest["tokenizer_hash"],
        dataset_desc="synthetic:tiny",
        tokenizer_desc="hf",
        sync_dir=str(sync),
        sync_keep_last=5,
    )
    # Local rotation keeps the last 2 full checkpoints (plus best).
    local_steps = sorted(p.name for p in (local / "checkpoints").glob("step_*.pt"))
    assert local_steps == ["step_2.pt", "step_3.pt"]
    # Every periodic save was synced immediately (no waiting for run end).
    sync_steps = sorted(p.name for p in (sync / "checkpoints").glob("step_*.pt"))
    assert sync_steps == ["step_1.pt", "step_2.pt", "step_3.pt"]
    pointer = json.loads((sync / "checkpoints" / "latest.json").read_text())
    assert pointer["path"] == "step_3.pt" and pointer["step"] == 3
    state = json.loads((sync / "sync_state.json").read_text())
    assert state["step"] == 3
    assert (sync / "metrics.jsonl").is_file()
    assert (sync / "summary.json").is_file()


def test_launch_parse_paths_command_and_resume_guard(tmp_path):
    args = launch.parse_args(
        [
            "--run-name",
            "run1",
            "--work-dir",
            str(tmp_path / "work"),
            "--drive-root",
            str(tmp_path / "drive"),
            "--steps",
            "4",
            "--resume",
            "auto",
        ]
    )
    assert args.run_dir == str(tmp_path / "work" / "runs" / "run1")
    assert args.sync_dir == str(tmp_path / "drive" / "runs" / "run1")
    assert args.log_file == str(tmp_path / "drive" / "runs" / "run1" / "train.log")
    assert args.train_args == ["--steps", "4"]
    cmd = launch.build_train_command(args)
    assert "-u" in cmd and cmd[cmd.index("-m") + 1] == "src.train"
    assert cmd[cmd.index("--run-dir") + 1] == args.run_dir
    assert cmd[cmd.index("--sync-dir") + 1] == args.sync_dir
    assert cmd[cmd.index("--resume") + 1] == "auto"
    assert cmd[-2:] == ["--steps", "4"]

    explicit = launch.parse_args(
        [
            "--run-dir",
            str(tmp_path / "local"),
            "--sync-dir",
            str(tmp_path / "drive2"),
            "--log-file",
            str(tmp_path / "custom.log"),
            "--data-manifest",
            "m.json",
        ]
    )
    assert explicit.log_file == str(tmp_path / "custom.log")
    assert explicit.train_args == ["--data-manifest", "m.json"]

    with pytest.raises(ValueError, match="--resume auto"):
        launch.parse_args(["--run-name", "x", "--resume", "none"])
    with pytest.raises(SystemExit):
        launch.parse_args([])


def test_launch_dry_run_finds_latest_sync_checkpoint_or_reports_fresh(
    tmp_path, capsys
):
    sync = tmp_path / "drive"
    ckpt_dir = sync / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    path = ckpt_dir / "step_3.pt"
    ckpt_ops.save_checkpoint(str(path), {"step": 3})
    ckpt_ops.update_latest(str(ckpt_dir), str(path), 3)

    result = launch.main(
        [
            "--run-dir",
            str(tmp_path / "local"),
            "--sync-dir",
            str(sync),
            "--dry-run",
            "--steps",
            "2",
        ]
    )
    assert result["dry_run"] is True
    assert result["latest_checkpoint"] == str(path)
    assert result["returncode"] == 0
    assert result["command"][result["command"].index("--resume") + 1] == "auto"
    out = capsys.readouterr().out
    assert "found Drive checkpoint" in out and "step 3" in out
    assert not (sync / "train.log").exists()

    fresh = launch.main(
        [
            "--run-name",
            "fresh",
            "--work-dir",
            str(tmp_path / "work"),
            "--drive-root",
            str(tmp_path / "drive_fresh"),
            "--dry-run",
        ]
    )
    assert fresh["latest_checkpoint"] is None
    out = capsys.readouterr().out
    assert "no Drive checkpoint found; starting fresh" in out


def _tiny_launch_flags(manifest_path: str, work: Path, drive: Path, name: str):
    return [
        "--run-name",
        name,
        "--work-dir",
        str(work),
        "--drive-root",
        str(drive),
        "--out",
        str(work / f"{name}_metrics.json"),
        "--data-manifest",
        manifest_path,
        "--attn",
        "gqa",
        "--n-kv-heads",
        "2",
        "--emb-dim",
        "32",
        "--n-heads",
        "4",
        "--n-layers",
        "1",
        "--expert-inner-dim",
        "32",
        "--context-length",
        "8",
        "--micro-batch",
        "2",
        "--grad-accum",
        "1",
        "--global-batch-tokens",
        "0",
        "--steps",
        "2",
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--eval-every",
        "0",
        "--eval-batches",
        "1",
        "--log-every",
        "1",
        "--save-every-min",
        "0",
        "--seed",
        "7",
    ]


def _seed_partial_run_at_step_one(manifest_path, manifest, local: Path, sync: Path):
    """Write a step-1 checkpoint (total_steps=2) to the Drive sync dir."""
    train_flags = [
        "--data-manifest",
        manifest_path,
        "--attn",
        "gqa",
        "--n-kv-heads",
        "2",
        "--emb-dim",
        "32",
        "--n-heads",
        "4",
        "--n-layers",
        "1",
        "--expert-inner-dim",
        "32",
        "--context-length",
        "8",
        "--micro-batch",
        "2",
        "--grad-accum",
        "1",
        "--global-batch-tokens",
        "0",
        "--steps",
        "2",
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--eval-every",
        "0",
        "--eval-batches",
        "1",
        "--log-every",
        "1",
        "--save-every-min",
        "0",
        "--seed",
        "7",
    ]
    cli = train_mod.parse_args(train_flags)
    manifest_obj = ShardManifest.from_file(manifest_path)
    cfg = train_mod.build_config(cli, vocab_size=manifest_obj.vocab_size)
    loader = ShardedBatchLoader(
        manifest_obj, context_length=8, micro_batch=2, grad_accum=1, seed=7
    )
    train_model(
        cfg,
        data_loader=loader,
        steps=2,
        micro_batch=2,
        grad_accum=1,
        lr=cli.lr,
        lr_min_frac=cli.lr_min_frac,
        warmup_steps=cli.warmup_steps,
        weight_decay=cli.weight_decay,
        beta1=cli.beta1,
        beta2=cli.beta2,
        grad_clip=cli.grad_clip,
        eval_every=cli.eval_every,
        eval_batches=cli.eval_batches,
        seed=7,
        device=torch.device("cpu"),
        log_every=cli.log_every,
        show_progress=False,
        precision="fp32",
        run_dir=str(local),
        resume="none",
        save_every_min=0,
        keep_last=2,
        keep_best=1,
        save_at_end=True,
        stop_step=1,
        manifest_hash=manifest_obj.manifest_hash,
        tokenizer_hash=manifest["tokenizer_hash"],
        dataset_desc=f"{manifest['dataset']}:{manifest['dataset_config']}",
        tokenizer_desc=manifest["tokenizer"],
        sync_dir=str(sync),
        sync_keep_last=2,
    )


def test_launch_resumes_from_drive_foreground_unbuffered_and_logs(tmp_path):
    manifest_path, manifest = _make_manifest_dir(tmp_path / "data")
    work = tmp_path / "work"
    drive = tmp_path / "drive"
    name = "launch_run"
    local = work / "runs" / name
    sync = drive / "runs" / name
    _seed_partial_run_at_step_one(manifest_path, manifest, local, sync)
    assert (sync / "checkpoints" / "step_1.pt").is_file()
    # Simulate a fresh Colab runtime: local run dir is gone, only Drive remains.
    shutil.rmtree(local)
    assert not local.exists()

    flags = _tiny_launch_flags(manifest_path, work, drive, name)
    result = launch.main(flags)
    assert result["returncode"] == 0
    assert result["latest_checkpoint"] == str(sync / "checkpoints" / "step_1.pt")

    log_path = sync / launch.LOG_NAME
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "# command=" in log_text and "--resume auto" in log_text
    assert "[launch] found Drive checkpoint" in log_text
    assert "step 1" in log_text
    # Child output was echoed to the log unbuffered/streamed.
    assert "[train] step 2/2" in log_text
    assert "tokens 32/32" in log_text or "tokens 16/32" in log_text
    assert "[resume] loaded" in log_text

    summary = json.loads((sync / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["tokens_seen"] == 32
    train_rows = [
        r for r in read_jsonl(str(sync / "metrics.jsonl")) if r["type"] == "train"
    ]
    assert [r["step"] for r in train_rows] == [1, 2]
    assert (local / "checkpoints" / "step_2.pt").is_file()

    # Re-running the exact same command keeps continuing (appends log, no restart).
    result2 = launch.main(flags)
    assert result2["returncode"] == 0
    assert result2["latest_checkpoint"] == str(sync / "checkpoints" / "step_2.pt")
    log_text2 = log_path.read_text(encoding="utf-8")
    headers = [
        line
        for line in log_text2.splitlines()
        if line.startswith("# launch ") and not line.startswith("# launch finished")
    ]
    assert len(headers) == 2
    assert log_text2.startswith("# launch ")
    train_rows2 = [
        r for r in read_jsonl(str(sync / "metrics.jsonl")) if r["type"] == "train"
    ]
    assert [r["step"] for r in train_rows2] == [1, 2]


def test_notebook_has_idempotent_setup_and_monitor_cells():
    notebook = json.loads(
        (Path(__file__).resolve().parent.parent / "colab" / "run.ipynb").read_text(
            encoding="utf-8"
        )
    )
    cells = notebook["cells"]
    all_text = "\n".join("".join(cell["source"]) for cell in cells)
    code_text = "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    )
    assert "setup (idempotent" in all_text.lower()
    assert "monitor" in all_text.lower()
    assert "launch.py" in code_text
    assert "Drive checkpoint" in all_text or "latest checkpoint" in all_text
    # Setup guards make it safe to re-run.
    setup_cell = next(
        "".join(cell["source"])
        for cell in cells
        if cell["cell_type"] == "code" and "drive.mount" in "".join(cell["source"])
    )
    assert "if not DRIVE_ROOT.exists()" in setup_cell
    assert 'if not (REPO_DIR / ".git").exists()' in setup_cell
    monitor_cell = next(
        "".join(cell["source"])
        for cell in cells
        if cell["cell_type"] == "code" and "src.status" in "".join(cell["source"])
    )
    assert "--run-dir" in monitor_cell