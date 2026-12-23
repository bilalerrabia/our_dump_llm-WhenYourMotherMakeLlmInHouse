"""Atomic checkpoint save/load, latest discovery and rotation helpers."""

from __future__ import annotations

import glob
import json
import os
import re

import torch

from src.data_format import atomic_write_json

FORMAT_VERSION = 1
CHECKPOINT_DIRNAME = "checkpoints"
LATEST_NAME = "latest.json"
BEST_NAME = "best.pt"
PAUSED_NAME = "PAUSED"
_STEP_RE = re.compile(r"^step_(\d+)\.pt$")


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def resolve_ckpt_dir(run_dir: str) -> str:
    """Return the checkpoint directory for a run or checkpoint directory."""
    run_dir = os.path.abspath(run_dir)
    nested = os.path.join(run_dir, CHECKPOINT_DIRNAME)
    if os.path.isdir(nested):
        return nested
    if os.path.isdir(run_dir) and (
        os.path.exists(os.path.join(run_dir, LATEST_NAME))
        or glob.glob(os.path.join(run_dir, "step_*.pt"))
        or os.path.exists(os.path.join(run_dir, BEST_NAME))
    ):
        return run_dir
    return nested


def save_checkpoint(path: str, state: dict) -> str:
    """Write a checkpoint atomically (temp file + fsync + os.replace)."""
    path = os.path.abspath(path)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_dir(parent)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


def load_checkpoint(path: str, map_location="cpu") -> dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint {path} did not contain a state dict")
    return state


def update_latest(ckpt_dir: str, step_path: str, step: int) -> str:
    pointer = os.path.join(ckpt_dir, LATEST_NAME)
    atomic_write_json(
        pointer,
        {
            "path": os.path.basename(step_path),
            "step": int(step),
        },
    )
    return pointer


def _step_number(path: str) -> int:
    match = _STEP_RE.match(os.path.basename(path))
    return int(match.group(1)) if match else -1


def find_latest(run_dir: str) -> str | None:
    """Find the latest valid checkpoint in a run (or checkpoint) directory."""
    ckpt_dir = resolve_ckpt_dir(run_dir)
    pointer = os.path.join(ckpt_dir, LATEST_NAME)
    if os.path.isfile(pointer):
        try:
            with open(pointer, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            candidate = os.path.join(ckpt_dir, data["path"])
            if os.path.isfile(candidate):
                try:
                    load_checkpoint(candidate)
                    return candidate
                except Exception:
                    pass
        except Exception:
            pass
    candidates = sorted(
        glob.glob(os.path.join(ckpt_dir, "step_*.pt")),
        key=_step_number,
        reverse=True,
    )
    for candidate in candidates:
        if ".tmp." in os.path.basename(candidate):
            continue
        try:
            load_checkpoint(candidate)
            return candidate
        except Exception:
            continue
    return None


def prune_checkpoints(
    run_dir: str, keep_last: int = 3, keep_best: int = 1
) -> dict:
    """Keep the last ``keep_last`` step checkpoints plus best checkpoint(s).

    Never deletes ``best.pt`` when ``keep_best > 0``. Returns kept/removed names.
    """
    ckpt_dir = resolve_ckpt_dir(run_dir)
    if not os.path.isdir(ckpt_dir):
        return {"kept": [], "removed": []}
    steps = sorted(
        glob.glob(os.path.join(ckpt_dir, "step_*.pt")), key=_step_number
    )
    keep_steps = steps[-keep_last:] if keep_last > 0 else []
    best_path = os.path.join(ckpt_dir, BEST_NAME)
    best_kept = [best_path] if keep_best > 0 and os.path.isfile(best_path) else []
    if keep_best <= 0 and os.path.isfile(best_path):
        os.remove(best_path)
    keep_set = {os.path.abspath(p) for p in keep_steps + best_kept}
    removed = []
    for path in steps:
        if os.path.abspath(path) not in keep_set:
            os.remove(path)
            removed.append(os.path.basename(path))
    kept = sorted(
        [os.path.basename(p) for p in keep_steps]
        + [os.path.basename(p) for p in best_kept if os.path.isfile(p)]
    )
    return {"kept": kept, "removed": removed}