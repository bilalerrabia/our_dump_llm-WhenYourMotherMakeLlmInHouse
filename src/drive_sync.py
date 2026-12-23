"""Drive sync helpers: atomic verified copies, pruning and restore.

The run directory stays on local disk for speed; ``--sync-dir`` mirrors it to
persistent storage (Google Drive on Colab). Every file write on the sync side
goes through a temp file + fsync + size/sha256 check + ``os.replace`` so a
disconnect mid-copy always leaves the previous valid file in place.

Sync layout (mirrors the run dir)::

    <sync_dir>/checkpoints/step_<N>.pt   latest ``--sync-keep-last`` full checkpoints
    <sync_dir>/checkpoints/best.pt       weights-only best model
    <sync_dir>/checkpoints/latest.json   pointer to the newest synced full checkpoint
    <sync_dir>/metrics.jsonl             copy up to ``metrics_offset`` bytes
    <sync_dir>/summary.json              atomic copy of the run summary
    <sync_dir>/sync_state.json           checkpoint pointer, sha256 and metrics offset
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone

from src import checkpoint as ckpt_ops
from src.data_format import atomic_write_bytes, atomic_write_json

SYNC_STATE_NAME = "sync_state.json"
SYNC_CKPT_DIRNAME = "checkpoints"
DEFAULT_SYNC_MAX_BYTES = int(3.7 * 1024**3)  # 3.7 GiB (~3.97 GB decimal)
DEFAULT_SYNC_KEEP_LAST = 2
_CHUNK = 1 << 20


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def directory_bytes(path: str) -> int:
    """Recursive sum of file sizes under ``path`` (0 if missing/not a dir)."""
    if not path or not os.path.isdir(path):
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return int(total)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_copy_file(src: str, dst: str) -> dict:
    """Copy ``src`` to ``dst`` atomically, verifying size and sha256.

    The temporary file is written, fsynced and verified before ``os.replace``;
    on any error the temp file is removed and the previous ``dst`` is kept.
    Returns ``{"path", "size", "sha256"}`` of the written file.
    """
    src = os.path.abspath(src)
    dst = os.path.abspath(dst)
    if src == dst:
        return {"path": dst, "size": os.path.getsize(dst), "sha256": sha256_file(dst)}
    parent = os.path.dirname(dst) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        with open(src, "rb") as in_f, open(tmp, "wb") as out_f:
            # copyfileobj lets tests inject a mid-copy failure.
            shutil.copyfileobj(in_f, out_f, _CHUNK)
            out_f.flush()
            os.fsync(out_f.fileno())
        expected_size = os.path.getsize(src)
        expected_sha = sha256_file(src)
        actual_size = os.path.getsize(tmp)
        actual_sha = sha256_file(tmp)
        if actual_size != expected_size or actual_sha != expected_sha:
            raise IOError(
                f"sync verification failed for {src}: size {actual_size} != "
                f"{expected_size} or sha256 {actual_sha} != {expected_sha}"
            )
        os.replace(tmp, dst)
        _fsync_dir(parent)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    return {"path": dst, "size": actual_size, "sha256": actual_sha}


def sync_ckpt_dir(sync_dir: str) -> str:
    return os.path.join(os.path.abspath(sync_dir), SYNC_CKPT_DIRNAME)


def sync_state_path(sync_dir: str) -> str:
    return os.path.join(os.path.abspath(sync_dir), SYNC_STATE_NAME)


def read_sync_state(sync_dir: str) -> dict:
    path = sync_state_path(sync_dir)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _update_sync_state(sync_dir: str, **fields) -> dict:
    state = read_sync_state(sync_dir)
    state.update(fields)
    state["updated_at"] = _now()
    atomic_write_json(sync_state_path(sync_dir), state)
    return state


def sync_checkpoint_to_drive(
    local_ckpt_path: str,
    sync_dir: str,
    step: int,
    *,
    metrics_offset: int | None = None,
) -> dict:
    """Copy a full checkpoint to the sync dir, update pointer and sync state."""
    dest_dir = sync_ckpt_dir(sync_dir)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(local_ckpt_path))
    info = atomic_copy_file(local_ckpt_path, dest)
    ckpt_ops.update_latest(dest_dir, dest, step)
    fields = {
        "checkpoint": os.path.basename(dest),
        "step": int(step),
        "checkpoint_sha256": info["sha256"],
        "checkpoint_size": info["size"],
    }
    if metrics_offset is not None:
        fields["metrics_offset"] = int(metrics_offset)
    _update_sync_state(sync_dir, **fields)
    return info


def sync_weights_best_to_drive(
    sync_dir: str,
    state: dict,
    step: int,
    *,
    val_loss: float | None = None,
) -> str:
    """Write a weights-only best checkpoint to the sync dir atomically."""
    dest_dir = sync_ckpt_dir(sync_dir)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, ckpt_ops.BEST_NAME)
    payload = {
        "format_version": state.get("format_version", ckpt_ops.FORMAT_VERSION),
        "config": state["config"],
        "model": state["model"],
        "step": int(step),
        "best_val_loss": (
            val_loss if val_loss is not None else state.get("best_val_loss")
        ),
        "weights_only": True,
        "timestamp": _now(),
    }
    ckpt_ops.save_checkpoint(dest, payload)
    _update_sync_state(
        sync_dir,
        best_sha256=sha256_file(dest),
        best_size=os.path.getsize(dest),
    )
    return dest


def sync_logs(
    sync_dir: str,
    metrics_jsonl: str | None,
    summary_json: str | None,
    *,
    metrics_offset: int | None = None,
) -> dict:
    """Atomically copy metrics.jsonl and summary.json to the sync dir."""
    os.makedirs(sync_dir, exist_ok=True)
    fields: dict = {}
    if metrics_jsonl and os.path.isfile(metrics_jsonl):
        src_size = os.path.getsize(metrics_jsonl)
        info = atomic_copy_file(
            metrics_jsonl, os.path.join(sync_dir, os.path.basename(metrics_jsonl))
        )
        offset = src_size if metrics_offset is None else min(int(metrics_offset), src_size)
        fields["metrics_offset"] = int(offset)
        fields["metrics_sha256"] = info["sha256"]
    if summary_json and os.path.isfile(summary_json):
        info = atomic_copy_file(
            summary_json, os.path.join(sync_dir, os.path.basename(summary_json))
        )
        fields["summary_sha256"] = info["sha256"]
        fields["summary_size"] = info["size"]
    if fields:
        _update_sync_state(sync_dir, **fields)
    return fields


def _step_number(path: str) -> int:
    base = os.path.basename(path)
    if base.startswith("step_") and base.endswith(".pt"):
        try:
            return int(base[5:-3])
        except ValueError:
            return -1
    return -1


def prune_sync_dir(
    sync_dir: str,
    keep_last: int = DEFAULT_SYNC_KEEP_LAST,
    max_bytes: int = DEFAULT_SYNC_MAX_BYTES,
    *,
    keep_best: bool = True,
) -> dict:
    """Keep the last ``keep_last`` full checkpoints plus best.pt under a byte cap.

    Orphan ``*.tmp.*`` files are removed. If the kept files exceed
    ``max_bytes``, the oldest full checkpoints are removed until the budget is
    met (the newest full checkpoint and best.pt are kept).
    """
    sync_dir = os.path.abspath(sync_dir)
    dest_dir = sync_ckpt_dir(sync_dir)
    if not os.path.isdir(sync_dir):
        return {"kept": [], "removed": [], "total_bytes": 0}
    removed: list[str] = []
    for folder in (sync_dir, dest_dir):
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if ".tmp." in name:
                path = os.path.join(folder, name)
                try:
                    os.remove(path)
                    removed.append(name)
                except OSError:
                    pass
    if not os.path.isdir(dest_dir):
        return {"kept": [], "removed": removed, "total_bytes": 0}

    steps = sorted(
        [
            os.path.join(dest_dir, name)
            for name in os.listdir(dest_dir)
            if name.startswith("step_") and name.endswith(".pt")
        ],
        key=_step_number,
    )
    keep_steps = steps[-keep_last:] if keep_last > 0 else []
    keep_set = {os.path.abspath(p) for p in keep_steps}
    for path in steps:
        if os.path.abspath(path) not in keep_set:
            try:
                os.remove(path)
                removed.append(os.path.basename(path))
            except OSError:
                pass
    best_path = os.path.join(dest_dir, ckpt_ops.BEST_NAME)
    best_kept = [best_path] if keep_best and os.path.isfile(best_path) else []
    if not keep_best and os.path.isfile(best_path):
        os.remove(best_path)
        removed.append(ckpt_ops.BEST_NAME)

    def dir_bytes() -> int:
        total = 0
        folders = [
            (sync_dir, False),
            (dest_dir, True),
        ]
        for folder, recursive in folders:
            if not os.path.isdir(folder):
                continue
            if recursive:
                walker = os.walk(folder)
                entries = [
                    (root, name)
                    for root, _dirs, files in walker
                    for name in files
                ]
            else:
                entries = [
                    (folder, name)
                    for name in os.listdir(folder)
                    if os.path.isfile(os.path.join(folder, name))
                ]
            for root, name in entries:
                if ".tmp." in name:
                    continue
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
        return total

    if max_bytes and max_bytes > 0:
        while len(keep_steps) > 1 and dir_bytes() > max_bytes:
            oldest = keep_steps.pop(0)
            try:
                os.remove(oldest)
                removed.append(os.path.basename(oldest))
            except OSError:
                break

    kept = sorted(
        [os.path.basename(p) for p in keep_steps if os.path.isfile(p)]
        + [os.path.basename(p) for p in best_kept if os.path.isfile(p)]
    )
    return {"kept": kept, "removed": sorted(removed), "total_bytes": dir_bytes()}


def restore_checkpoint_from_sync(
    run_dir: str | None,
    ckpt_dir: str | None,
    sync_dir: str,
    metrics_jsonl: str | None = None,
    summary_json: str | None = None,
) -> dict | None:
    """Pick the newer valid checkpoint (local vs sync) and restore from sync if needed.

    Returns None if neither side has a valid checkpoint. When the sync copy is
    chosen it is copied atomically into ``ckpt_dir``, ``latest.json`` is
    updated, and metrics.jsonl is restored up to the synced append offset plus
    summary.json.
    """
    local_search = run_dir or ckpt_dir
    local_path = None
    try:
        local_path = ckpt_ops.find_latest(local_search) if local_search else None
    except Exception:
        local_path = None
    sync_path = None
    try:
        sync_path = ckpt_ops.find_latest(sync_dir)
    except Exception:
        sync_path = None
    if local_path is None and sync_path is None:
        return None

    def step_of(path: str | None) -> int:
        if path is None:
            return -1
        try:
            state = ckpt_ops.load_checkpoint(path, map_location="cpu")
            return int(state.get("step", _step_number(path)))
        except Exception:
            return -1

    local_step = step_of(local_path)
    sync_step = step_of(sync_path)
    if sync_path is not None and sync_step >= local_step:
        chosen_from_sync = True
    else:
        chosen_from_sync = False

    if not chosen_from_sync:
        return {
            "source": "local",
            "path": local_path,
            "step": local_step,
            "restored_metrics": False,
            "restored_summary": False,
        }

    dest_dir = ckpt_dir
    if dest_dir is None and run_dir is not None:
        dest_dir = os.path.join(run_dir, ckpt_ops.CHECKPOINT_DIRNAME)
    if dest_dir is None:
        assert sync_path is not None
        dest_dir = os.path.dirname(sync_path)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(sync_path))
    info = atomic_copy_file(sync_path, dest)
    ckpt_ops.update_latest(dest_dir, dest, sync_step)

    state = read_sync_state(sync_dir)
    restored_metrics = False
    sync_metrics = os.path.join(sync_dir, "metrics.jsonl")
    if metrics_jsonl and os.path.isfile(sync_metrics):
        offset = state.get("metrics_offset")
        total = os.path.getsize(sync_metrics)
        if offset is None:
            offset = total
        offset = max(0, min(int(offset), total))
        with open(sync_metrics, "rb") as handle:
            data = handle.read(offset)
        if data or offset == 0:
            atomic_write_bytes(metrics_jsonl, data)
            restored_metrics = True

    restored_summary = False
    sync_summary = os.path.join(sync_dir, "summary.json")
    if summary_json and os.path.isfile(sync_summary):
        atomic_copy_file(sync_summary, summary_json)
        restored_summary = True

    _update_sync_state(sync_dir, restored_from_sync=True)
    return {
        "source": "sync",
        "path": dest,
        "step": sync_step,
        "sha256": info["sha256"],
        "restored_metrics": restored_metrics,
        "restored_summary": restored_summary,
    }