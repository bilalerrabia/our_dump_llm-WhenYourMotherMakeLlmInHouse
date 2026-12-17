"""Stage 4A tests: Drive sync, pruning, restore and exact resume accounting."""

import json
import os
import shutil

import pytest
import torch

from src import checkpoint as ckpt_ops
from src import drive_sync
from src.LLM_arch.config import GPTConfig
from src.logging_utils import read_jsonl
from src.train import train_model


def _tiny_cfg(**overrides):
    base = dict(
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
    base.update(overrides)
    return GPTConfig(**base)


def _run(
    run_dir,
    *,
    sync_dir=None,
    steps=20,
    stop_step=None,
    resume="none",
    eval_every=0,
    log_every=1,
    save_at_end=True,
    sync_keep_last=2,
    sync_max_bytes=drive_sync.DEFAULT_SYNC_MAX_BYTES,
    save_every_min=0.0,
    keep_last=3,
):
    torch.manual_seed(0)
    data = torch.randint(0, 64, (600,))
    cfg = _tiny_cfg()
    return train_model(
        cfg,
        data[:500],
        data[500:],
        steps=steps,
        micro_batch=2,
        grad_accum=1,
        lr=1e-3,
        weight_decay=0.0,
        grad_clip=1.0,
        eval_every=eval_every,
        eval_batches=1,
        seed=0,
        device=torch.device("cpu"),
        log_every=log_every,
        show_progress=False,
        precision="fp32",
        run_dir=str(run_dir),
        resume=resume,
        save_every_min=save_every_min,
        keep_last=keep_last,
        save_at_end=save_at_end,
        stop_step=stop_step,
        sync_dir=str(sync_dir) if sync_dir is not None else None,
        sync_keep_last=sync_keep_last,
        sync_max_bytes=sync_max_bytes,
    )


def test_delete_local_dir_resume_from_sync_matches_uninterrupted(tmp_path):
    full_dir = tmp_path / "full"
    full_metrics, _ = _run(full_dir, steps=20)

    local = tmp_path / "local"
    sync = tmp_path / "drive"
    _run(local, sync_dir=sync, steps=20, stop_step=10)
    assert (sync / "checkpoints" / "step_10.pt").is_file()
    assert (sync / "metrics.jsonl").is_file()
    assert (sync / "summary.json").is_file()
    shutil.rmtree(local)
    assert not local.exists()

    resumed_metrics, _ = _run(local, sync_dir=sync, steps=20, resume="auto")
    assert resumed_metrics["final_val_loss"] == pytest.approx(
        full_metrics["final_val_loss"], abs=1e-6
    )
    assert resumed_metrics["tokens_seen"] == full_metrics["tokens_seen"]

    full_rows = [r for r in read_jsonl(str(full_dir / "metrics.jsonl")) if r["type"] == "train"]
    resumed_rows = [r for r in read_jsonl(str(local / "metrics.jsonl")) if r["type"] == "train"]
    assert [r["step"] for r in full_rows] == [r["step"] for r in resumed_rows]
    assert [r["step"] for r in resumed_rows] == list(range(1, 21))
    for a, b in zip(full_rows, resumed_rows):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-9)
        assert a["lr"] == pytest.approx(b["lr"], abs=1e-12)
    assert json.loads((local / "summary.json").read_text())["status"] == "complete"
    assert json.loads((sync / "summary.json").read_text())["status"] == "complete"


def test_newer_valid_checkpoint_wins_between_local_and_sync(tmp_path):
    local = tmp_path / "local"
    sync = tmp_path / "drive"
    _run(local, sync_dir=sync, steps=12, stop_step=4)
    _run(local, sync_dir=sync, steps=12, stop_step=8, resume="auto")
    # Local and sync both at step 8; make a stale local checkpoint at step 12
    # only in local by restoring older then adding step 12 locally, then
    # resume from sync at step 8 must beat it? Here both are step 8, so create
    # newer local checkpoint by running stop_step=12 without syncing.
    local_ckpt_dir = local / "checkpoints"
    # Copy sync step 8 into local under step_12 name to simulate a newer local.
    state = ckpt_ops.load_checkpoint(str(sync / "checkpoints" / "step_8.pt"))
    state["step"] = 12
    ckpt_ops.save_checkpoint(str(local_ckpt_dir / "step_12.pt"), state)
    ckpt_ops.update_latest(str(local_ckpt_dir), str(local_ckpt_dir / "step_12.pt"), 12)
    chosen = drive_sync.restore_checkpoint_from_sync(
        str(local), str(local_ckpt_dir), str(sync)
    )
    assert chosen["source"] == "local" and chosen["step"] == 12

    # Delete local; sync (step 8) must be restored.
    shutil.rmtree(local)
    os.makedirs(local)
    restored = drive_sync.restore_checkpoint_from_sync(
        str(local),
        str(local / "checkpoints"),
        str(sync),
        metrics_jsonl=str(local / "metrics.jsonl"),
        summary_json=str(local / "summary.json"),
    )
    assert restored["source"] == "sync" and restored["step"] == 8
    assert (local / "checkpoints" / "step_8.pt").is_file()
    assert (local / "summary.json").is_file()
    assert (local / "metrics.jsonl").is_file()


def test_interrupted_sync_copy_keeps_previous_checkpoint(tmp_path, monkeypatch):
    sync = tmp_path / "drive"
    src = tmp_path / "src.pt"
    ckpt_ops.save_checkpoint(str(src), {"step": 1, "model": {"w": torch.ones(4)}})
    first = drive_sync.atomic_copy_file(str(src), str(sync / "checkpoints" / "step_1.pt"))
    assert first["sha256"] == drive_sync.sha256_file(str(src))
    dest = sync / "checkpoints" / "step_1.pt"
    old_bytes = dest.read_bytes()

    new_src = tmp_path / "new.pt"
    ckpt_ops.save_checkpoint(str(new_src), {"step": 1, "model": {"w": torch.zeros(8)}})
    real_copy = drive_sync.shutil.copyfileobj

    def failing_copy(in_f, out_f, length):
        with open(new_src, "rb") as handle:
            data = handle.read()
        out_f.write(data[:5])
        raise OSError("simulated disconnect mid-copy")

    monkeypatch.setattr(drive_sync.shutil, "copyfileobj", failing_copy)
    with pytest.raises(OSError):
        drive_sync.atomic_copy_file(str(new_src), str(dest))
    monkeypatch.setattr(drive_sync.shutil, "copyfileobj", real_copy)
    assert dest.read_bytes() == old_bytes
    assert list(sync.rglob("*.tmp.*")) == []

    # A truncated orphan temp file (hard kill during copy) is ignored/pruned.
    orphan = sync / "checkpoints" / "step_2.pt.tmp.999"
    orphan.write_bytes(b"truncated")
    assert ckpt_ops.find_latest(str(sync)) == str(dest.resolve())
    pruned = drive_sync.prune_sync_dir(str(sync))
    assert not orphan.exists()
    assert "step_1.pt" in pruned["kept"]


def test_prune_sync_limits_and_budget(tmp_path):
    sync = tmp_path / "drive"
    ckpt_dir = sync / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    sizes = {1: 400, 2: 400, 3: 400, 4: 400}
    for step, size in sizes.items():
        (ckpt_dir / f"step_{step}.pt").write_bytes(b"x" * size)
    (ckpt_dir / "best.pt").write_bytes(b"b" * 200)
    (sync / "metrics.jsonl").write_bytes(b"m" * 10)

    result = drive_sync.prune_sync_dir(
        str(sync), keep_last=2, max_bytes=10_000_000
    )
    assert set(result["kept"]) == {"step_3.pt", "step_4.pt", "best.pt"}
    assert "step_1.pt" in result["removed"] and "step_2.pt" in result["removed"]
    assert result["total_bytes"] <= 2 * 400 + 200 + 10

    result2 = drive_sync.prune_sync_dir(str(sync), keep_last=2, max_bytes=650)
    assert "step_3.pt" in result2["removed"]
    assert set(result2["kept"]) == {"step_4.pt", "best.pt"}
    assert result2["total_bytes"] <= 650
    assert not (ckpt_dir / "step_3.pt").exists()
    # Newest full checkpoint and weights-only best always survive.
    assert (ckpt_dir / "step_4.pt").exists()
    assert (ckpt_dir / "best.pt").exists()


def test_sync_keeps_two_full_checkpoints_and_weights_only_best(tmp_path):
    local = tmp_path / "local"
    sync = tmp_path / "drive"
    _run(local, sync_dir=sync, steps=12, stop_step=4, eval_every=4)
    _run(local, sync_dir=sync, steps=12, stop_step=8, eval_every=4, resume="auto")
    _run(local, sync_dir=sync, steps=12, eval_every=4, resume="auto")

    sync_ckpts = sorted(p.name for p in (sync / "checkpoints").glob("step_*.pt"))
    assert sync_ckpts == ["step_12.pt", "step_8.pt"]
    best_path = sync / "checkpoints" / "best.pt"
    assert best_path.is_file()
    best = ckpt_ops.load_checkpoint(str(best_path))
    assert best.get("weights_only") is True
    assert set(best) == {
        "format_version", "config", "model", "step", "best_val_loss",
        "weights_only", "timestamp",
    }
    assert "optimizer" not in best
    # sync latest pointer and logs/summary are present and valid.
    assert (sync / "checkpoints" / "latest.json").is_file()
    sync_state = drive_sync.read_sync_state(str(sync))
    assert sync_state["step"] == 12
    assert sync_state["metrics_offset"] == (local / "metrics.jsonl").stat().st_size
    assert (sync / "metrics.jsonl").read_bytes() == (local / "metrics.jsonl").read_bytes()
    assert (sync / "summary.json").is_file()
    assert best["step"] in {4, 8, 12}
    assert best["best_val_loss"] is not None


def test_interval_counters_restored_for_exact_first_eval_after_resume(tmp_path):
    full_dir = tmp_path / "full"
    full_metrics, _ = _run(
        full_dir,
        steps=20,
        eval_every=4,
        log_every=0,
        save_every_min=1e-9,
        keep_last=20,
    )
    step_tokens = 2 * 1 * 8
    ckpt = ckpt_ops.load_checkpoint(str(full_dir / "checkpoints" / "step_10.pt"))
    interval = ckpt["interval_state"]
    assert interval["steps"] == 2  # steps 9 and 10 since eval at 8
    assert interval["tokens"] == 2 * step_tokens

    # Simulate a crash at the step-10 checkpoint: copy checkpoint + metrics rows
    # up to step 10 into a fresh local dir and resume.
    split_dir = tmp_path / "split"
    split_ckpt_dir = split_dir / "checkpoints"
    split_ckpt_dir.mkdir(parents=True)
    shutil.copy2(
        full_dir / "checkpoints" / "step_10.pt", split_ckpt_dir / "step_10.pt"
    )
    ckpt_ops.update_latest(
        str(split_ckpt_dir), str(split_ckpt_dir / "step_10.pt"), 10
    )
    full_records = read_jsonl(str(full_dir / "metrics.jsonl"))
    with open(split_dir / "metrics.jsonl", "w", encoding="utf-8") as handle:
        for record in full_records:
            if record.get("type") == "eval" and record.get("step", 0) <= 8:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

    resumed_metrics, _ = _run(
        split_dir,
        steps=20,
        resume="auto",
        eval_every=4,
        log_every=0,
    )

    full_evals = [r for r in full_records if r["type"] == "eval"]
    resumed_evals = [
        r for r in read_jsonl(str(split_dir / "metrics.jsonl")) if r["type"] == "eval"
    ]
    assert [r["step"] for r in full_evals] == [4, 8, 12, 16, 20]
    assert [r["step"] for r in resumed_evals] == [4, 8, 12, 16, 20]
    for a, b in zip(full_evals, resumed_evals):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-9)
        assert a["tokens_seen"] == b["tokens_seen"]
    assert resumed_metrics["final_val_loss"] == pytest.approx(
        full_metrics["final_val_loss"], abs=1e-6
    )
    # First eval after resume (step 12) covers steps 9..12 (4 steps, 4*T tokens).
    row12 = resumed_evals[2]
    assert row12["tokens_seen"] - resumed_evals[1]["tokens_seen"] == 4 * step_tokens
    assert row12["tokens_per_s"] == pytest.approx(
        4 * step_tokens / (row12["step_time_s"] * 4), rel=1e-6
    )