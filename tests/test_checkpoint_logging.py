"""Tests for checkpoint atomicity/rotation and JSONL/summary logging."""

import json
import os

import pytest
import torch

from src import checkpoint as ckpt
from src.logging_utils import JSONLLogger, MetricsState, read_jsonl, write_summary_atomic


def _state(step: int):
    model = torch.nn.Linear(4, 2)
    return {
        "format_version": ckpt.FORMAT_VERSION,
        "step": step,
        "model": model.state_dict(),
        "tokens_seen": step * 16,
    }


def test_save_load_checkpoint_atomic_and_no_temp_files(tmp_path):
    path = tmp_path / "ckpt" / "step_1.pt"
    state = _state(1)
    state["meta"] = {"note": "hello"}
    ckpt.save_checkpoint(str(path), state)
    assert path.exists()
    assert not [p for p in path.parent.iterdir() if ".tmp." in p.name]
    loaded = ckpt.load_checkpoint(str(path))
    assert loaded["step"] == 1
    assert loaded["meta"] == {"note": "hello"}
    assert torch.equal(loaded["model"]["weight"], state["model"]["weight"])


def test_failed_save_keeps_previous_valid_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "run" / "checkpoints" / "step_5.pt"
    ckpt.save_checkpoint(str(path), _state(5))
    previous = path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ckpt.torch, "save", boom)
    with pytest.raises(OSError, match="disk full"):
        ckpt.save_checkpoint(str(path), _state(6))
    assert path.read_bytes() == previous
    assert not [p for p in path.parent.iterdir() if ".tmp." in p.name]
    assert ckpt.load_checkpoint(str(path))["step"] == 5


def test_find_latest_uses_pointer_then_fallback_ignoring_corrupt(tmp_path):
    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for step in (1, 2, 3):
        ckpt.save_checkpoint(str(ckpt_dir / f"step_{step}.pt"), _state(step))
    ckpt.update_latest(str(ckpt_dir), str(ckpt_dir / "step_2.pt"), 2)
    assert ckpt.find_latest(str(run_dir)) == str(ckpt_dir / "step_2.pt")
    assert ckpt.find_latest(str(ckpt_dir)) == str(ckpt_dir / "step_2.pt")

    # Broken latest pointer falls back to highest valid step.
    (ckpt_dir / "latest.json").write_text("{not json")
    assert ckpt.find_latest(str(run_dir)) == str(ckpt_dir / "step_3.pt")

    # Corrupt newest file is skipped; previous valid is returned.
    (ckpt_dir / "step_3.pt").write_bytes(b"garbage")
    assert ckpt.find_latest(str(run_dir)) == str(ckpt_dir / "step_2.pt")

    # Temp checkpoint files are never returned.
    (ckpt_dir / "step_9.pt.tmp.123").write_bytes(b"partial")
    assert ckpt.find_latest(str(run_dir)) == str(ckpt_dir / "step_2.pt")


def test_prune_checkpoints_keeps_last_k_and_best(tmp_path):
    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for step in range(1, 6):
        ckpt.save_checkpoint(str(ckpt_dir / f"step_{step}.pt"), _state(step))
    ckpt.save_checkpoint(str(ckpt_dir / "best.pt"), _state(99))
    result = ckpt.prune_checkpoints(str(run_dir), keep_last=2, keep_best=1)
    remaining = sorted(p.name for p in ckpt_dir.iterdir())
    assert remaining == ["best.pt", "step_4.pt", "step_5.pt"]
    assert set(result["removed"]) == {"step_1.pt", "step_2.pt", "step_3.pt"}
    assert "best.pt" in result["kept"]
    # Pruning again with keep_best=0 deletes best as well.
    ckpt.prune_checkpoints(str(run_dir), keep_last=1, keep_best=0)
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["step_5.pt"]


def test_jsonl_logger_valid_lines_nonfinite_guard_and_reopen(tmp_path):
    path = tmp_path / "metrics.jsonl"
    logger = JSONLLogger(str(path))
    logger.log({"type": "eval", "step": 1, "val_loss": 2.5, "nested": [1, 2]})
    # Reopen before process exit: line must be visible on disk.
    with open(path, "r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["val_loss"] == 2.5

    with pytest.raises(ValueError):
        logger.log({"type": "eval", "val_loss": float("nan")})
    with pytest.raises(ValueError):
        logger.log({"type": "eval", "val_loss": float("inf")})
    assert len(path.read_text().splitlines()) == 1

    logger.log({"type": "eval", "step": 2, "val_loss": 2.4})
    second = JSONLLogger(str(path), append=True)
    second.log({"type": "train", "step": 3, "ce": 1.0})
    records = read_jsonl(str(path))
    assert [r["step"] for r in records] == [1, 2, 3]
    assert records[2]["type"] == "train"


def test_jsonl_logger_calls_fsync(tmp_path, monkeypatch):
    calls = []
    real_fsync = os.fsync

    def tracking(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", tracking)
    logger = JSONLLogger(str(tmp_path / "m.jsonl"))
    logger.log({"type": "eval", "step": 1})
    assert calls
    # Truncating logger (append=False) starts from an empty file.
    trunc = JSONLLogger(str(tmp_path / "t.jsonl"), append=False)
    trunc.log({"type": "eval", "step": 10})
    trunc2 = JSONLLogger(str(tmp_path / "t.jsonl"), append=False)
    trunc2.log({"type": "eval", "step": 11})
    assert [r["step"] for r in read_jsonl(str(tmp_path / "t.jsonl"))] == [11]


def test_metrics_state_tokens_per_s_excludes_eval_time():
    state = MetricsState()
    state.add_train(2.0, 100, steps=2)
    state.add_eval(50.0)
    assert state.train_time_s == 2.0
    assert state.eval_time_s == 50.0
    assert state.tokens_per_s == pytest.approx(50.0)
    state.add_train(1.0, 200)
    assert state.tokens_train == 300
    assert state.steps == 3
    assert state.tokens_per_s == pytest.approx(100.0)


def test_write_summary_atomic_and_json(tmp_path):
    path = tmp_path / "run" / "summary.json"
    summary = {"status": "running", "final_val_loss": 1.25, "config": {"lr": 1e-4}}
    assert write_summary_atomic(str(path), summary) == str(path)
    assert json.loads(path.read_text()) == summary
    assert not [p for p in path.parent.iterdir() if ".tmp." in p.name]