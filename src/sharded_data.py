"""Memmapped shard loader with deterministic windows and exact resume state.

Implements PLAN_COLAB.md item 12.  Windows have length ``context_length``
targets (``T+1`` source tokens) with stride ``T`` and never cross a shard
boundary.  Each epoch is a deterministic permutation of all train windows;
``state_dict``/``load_state_dict`` capture the exact next-batch position at
optimizer-step boundaries.

CLI:
    python -m src.sharded_data verify --manifest /content/data/manifest.json
    python -m src.sharded_data copy --manifest DRIVE/data/manifest.json \\
        --src DRIVE/data --dst /content/data
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_format import (
    MANIFEST_NAME,
    atomic_write_bytes,
    atomic_write_json,
    compute_manifest_hash,
    numpy_dtype,
    read_manifest,
    validate_manifest,
    verify_manifest_files,
)


def count_windows(tokens: int, context_length: int) -> int:
    """Number of non-overlapping-start windows that fit inside a shard."""
    if context_length < 1:
        raise ValueError("context_length must be >= 1")
    if tokens < context_length + 1:
        return 0
    return (tokens - 1) // context_length


class ShardManifest:
    """Validated manifest document bound to its directory."""

    def __init__(self, path: str, data: dict):
        self.path = os.path.abspath(path)
        self.base_dir = os.path.dirname(self.path) or "."
        self.data = data

    @classmethod
    def from_file(cls, path: str, *, verify: bool = True) -> "ShardManifest":
        path_abs = os.path.abspath(path)
        data = read_manifest(path_abs)
        if verify:
            verify_manifest_files(data, os.path.dirname(path_abs) or ".")
        return cls(path_abs, data)

    @property
    def dtype_name(self) -> str:
        return self.data["dtype"]

    @property
    def np_dtype(self) -> np.dtype:
        return numpy_dtype(self.dtype_name)

    @property
    def vocab_size(self) -> int:
        return int(self.data["vocab_size"])

    @property
    def eos_token_id(self) -> int:
        return int(self.data["eos_token_id"])

    @property
    def train_tokens(self) -> int:
        return int(self.data["train_tokens"])

    @property
    def val_tokens(self) -> int:
        return int(self.data["val_tokens"])

    @property
    def manifest_hash(self) -> str:
        return compute_manifest_hash(self.data)

    def shard_entries(self, split: str) -> list[dict]:
        if split == "train":
            return list(self.data["shards"])
        if split == "val":
            return [] if self.data["val_shard"] is None else [self.data["val_shard"]]
        raise ValueError(f"unknown split {split!r}")

    def shard_paths(self, split: str) -> list[str]:
        return [
            os.path.join(self.base_dir, entry["path"])
            for entry in self.shard_entries(split)
        ]


class MMapShards:
    """Read-only numpy memmaps for one split."""

    def __init__(
        self,
        manifest: ShardManifest | str,
        split: str = "train",
        *,
        verify: bool = True,
    ) -> None:
        if not isinstance(manifest, ShardManifest):
            manifest = ShardManifest.from_file(str(manifest), verify=verify)
        elif verify and split in {"train", "val"}:
            # Caller may have built a manifest with verify=False; re-check here.
            verify_manifest_files(manifest.data, manifest.base_dir)
        self.manifest = manifest
        self.split = split
        self.entries = manifest.shard_entries(split)
        if not self.entries:
            raise ValueError(f"manifest has no {split} shard")
        self.dtype_name = manifest.dtype_name
        self.np_dtype = manifest.np_dtype
        self.arrays: list[np.memmap] = []
        self.tokens_per_shard: list[int] = []
        for entry in self.entries:
            full = os.path.join(manifest.base_dir, entry["path"])
            tokens = int(entry["tokens"])
            expected_bytes = tokens * self.np_dtype.itemsize
            if os.path.getsize(full) != expected_bytes:
                raise ValueError(
                    f"{entry['path']} size {os.path.getsize(full)} != {expected_bytes}"
                )
            array = np.memmap(
                full, dtype=self.np_dtype, mode="r", shape=(tokens,)
            )
            self.arrays.append(array)
            self.tokens_per_shard.append(tokens)
        self.total_tokens = sum(self.tokens_per_shard)

    def window_counts(self, context_length: int) -> list[int]:
        return [
            count_windows(tokens, context_length)
            for tokens in self.tokens_per_shard
        ]

    def get_window(
        self, shard_index: int, window_index: int, context_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= shard_index < len(self.arrays):
            raise IndexError(f"shard index {shard_index} out of range")
        array = self.arrays[shard_index]
        start = int(window_index) * int(context_length)
        end = start + int(context_length) + 1
        if start < 0 or end > len(array):
            raise IndexError(
                f"window {window_index} needs tokens [{start}, {end}) but shard "
                f"{shard_index} has {len(array)} tokens"
            )
        chunk = array[start:end]
        return chunk[:context_length], chunk[1 : context_length + 1]


class WindowSampler:
    """Deterministic epoch permutation with PCG64 seeded by ``seed + epoch``."""

    def __init__(self, total_windows: int, seed: int, epoch: int = 0) -> None:
        if total_windows < 1:
            raise ValueError("total_windows must be >= 1")
        self.total_windows = int(total_windows)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.perm = self._make_perm(self.epoch)

    def _make_perm(self, epoch: int) -> np.ndarray:
        generator = np.random.Generator(
            np.random.PCG64(self.seed + int(epoch))
        )
        return generator.permutation(self.total_windows)

    def reset(self, epoch: int | None = None) -> None:
        if epoch is not None:
            self.epoch = int(epoch)
            self.perm = self._make_perm(self.epoch)

    def __len__(self) -> int:
        return self.total_windows

    def __getitem__(self, index: int) -> int:
        return int(self.perm[index])


class ShardedBatchLoader:
    """Deterministic memmapped loader for training micro-batches and val."""

    def __init__(
        self,
        manifest: ShardManifest | str,
        context_length: int,
        micro_batch: int,
        grad_accum: int,
        seed: int,
        *,
        verify: bool = True,
    ) -> None:
        if not isinstance(manifest, ShardManifest):
            manifest = ShardManifest.from_file(str(manifest), verify=verify)
        elif verify:
            verify_manifest_files(manifest.data, manifest.base_dir)
        if context_length < 1:
            raise ValueError("context_length must be >= 1")
        if micro_batch < 1:
            raise ValueError("micro_batch must be >= 1")
        if grad_accum < 1:
            raise ValueError("grad_accum must be >= 1")
        self.manifest = manifest
        self.context_length = int(context_length)
        self.micro_batch = int(micro_batch)
        self.grad_accum = int(grad_accum)
        self.seed = int(seed)
        self.windows_per_step = self.micro_batch * self.grad_accum

        self.train_shards = MMapShards(manifest, "train", verify=False)
        self.train_window_counts = self.train_shards.window_counts(
            self.context_length
        )
        self._train_active, self._train_offsets = self._build_index(
            self.train_window_counts
        )
        self.total_windows = sum(self.train_window_counts)
        if self.total_windows < 1:
            raise ValueError("train shards are too small for one context window")

        self.val_shards = None
        self.val_window_counts: list[int] = []
        self._val_active: list[tuple[int, int]] = []
        self._val_offsets: list[int] = [0]
        self.val_total_windows = 0
        if manifest.data["val_shard"] is not None:
            self.val_shards = MMapShards(manifest, "val", verify=False)
            self.val_window_counts = self.val_shards.window_counts(
                self.context_length
            )
            self._val_active, self._val_offsets = self._build_index(
                self.val_window_counts
            )
            self.val_total_windows = sum(self.val_window_counts)

        self.epoch = 0
        self.epoch_perm = self._perm_for_epoch(0)
        self.epoch_offset = 0
        self.windows_consumed = 0
        self.cursor_steps = 0
        self.val_cursor = 0

    @staticmethod
    def _build_index(counts: list[int]):
        active: list[tuple[int, int]] = []
        offsets = [0]
        running = 0
        for shard_index, count in enumerate(counts):
            if count > 0:
                active.append((shard_index, count))
                running += count
                offsets.append(running)
        return active, offsets

    def _perm_for_epoch(self, epoch: int) -> np.ndarray:
        generator = np.random.Generator(np.random.PCG64(self.seed + int(epoch)))
        return generator.permutation(self.total_windows)

    # --- window lookup ----------------------------------------------------

    @staticmethod
    def _locate(offsets: list[int], global_index: int):
        if global_index < 0 or global_index >= offsets[-1]:
            raise IndexError(f"window index {global_index} out of range")
        active_index = bisect.bisect_right(offsets, global_index) - 1
        local_index = global_index - offsets[active_index]
        return active_index, local_index

    def _train_window(self, global_index: int):
        active_index, local_index = self._locate(self._train_offsets, global_index)
        shard_index, _ = self._train_active[active_index]
        return self.train_shards.get_window(
            shard_index, local_index, self.context_length
        )

    def _val_window(self, global_index: int):
        if self.val_shards is None or self.val_total_windows < 1:
            raise ValueError("manifest has no validation windows")
        active_index, local_index = self._locate(self._val_offsets, global_index)
        shard_index, _ = self._val_active[active_index]
        return self.val_shards.get_window(
            shard_index, local_index, self.context_length
        )

    def _batch_from_indices(self, indices, *, split: str):
        xs = []
        ys = []
        window_fn = self._train_window if split == "train" else self._val_window
        for global_index in indices:
            x, y = window_fn(global_index)
            xs.append(np.asarray(x))
            ys.append(np.asarray(y))
        x_arr = np.stack(xs).astype(np.int64)
        y_arr = np.stack(ys).astype(np.int64)
        return torch.from_numpy(x_arr), torch.from_numpy(y_arr)

    # --- training stream --------------------------------------------------

    def _draw_train_indices(self, count: int) -> list[int]:
        indices: list[int] = []
        for _ in range(count):
            if self.epoch_offset >= self.total_windows:
                self.epoch += 1
                self.epoch_perm = self._perm_for_epoch(self.epoch)
                self.epoch_offset = 0
            indices.append(int(self.epoch_perm[self.epoch_offset]))
            self.epoch_offset += 1
            self.windows_consumed += 1
        return indices

    def next_optimizer_step(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return ``grad_accum`` micro-batches ``(inputs, targets)``.

        Each item has shape ``(micro_batch, context_length)``; together they
        consume ``micro_batch * grad_accum`` distinct windows in permutation
        order.
        """
        micro_batches = []
        for _ in range(self.grad_accum):
            indices = self._draw_train_indices(self.micro_batch)
            micro_batches.append(
                self._batch_from_indices(indices, split="train")
            )
        self.cursor_steps += 1
        if self.cursor_steps != self.windows_consumed // self.windows_per_step:
            raise RuntimeError("internal cursor accounting mismatch")
        return micro_batches

    # --- validation stream ------------------------------------------------

    def reset_val(self) -> None:
        self.val_cursor = 0

    def next_val_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the next fixed ordered val micro-batch (cycles at the end)."""
        if self.val_shards is None or self.val_total_windows < 1:
            raise ValueError("manifest has no validation windows")
        indices: list[int] = []
        for _ in range(self.micro_batch):
            if self.val_cursor >= self.val_total_windows:
                self.val_cursor = 0
            indices.append(self.val_cursor)
            self.val_cursor += 1
        return self._batch_from_indices(indices, split="val")

    # --- exact resume state ----------------------------------------------

    def set_micro_batch(self, micro_batch: int, grad_accum: int) -> None:
        """Change micro/accum grouping while keeping windows per step fixed."""
        micro_batch = int(micro_batch)
        grad_accum = int(grad_accum)
        if micro_batch < 1 or grad_accum < 1:
            raise ValueError("micro_batch and grad_accum must be >= 1")
        if micro_batch * grad_accum != self.windows_per_step:
            raise ValueError(
                "micro_batch * grad_accum must stay unchanged "
                f"({micro_batch}*{grad_accum} != {self.windows_per_step})"
            )
        self.micro_batch = micro_batch
        self.grad_accum = grad_accum

    def state_dict(self) -> dict:
        epoch, offset = divmod(self.windows_consumed, self.total_windows)
        return {
            "epoch": epoch,
            "epoch_offset": offset,
            "cursor_steps": self.cursor_steps,
            "windows_consumed": self.windows_consumed,
            "data_seed": self.seed,
            "manifest_hash": self.manifest.manifest_hash,
            "context_length": self.context_length,
            "micro_batch": self.micro_batch,
            "grad_accum": self.grad_accum,
            "total_windows": self.total_windows,
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("loader state must be a dict")
        expected_hash = self.manifest.manifest_hash
        if state.get("manifest_hash") != expected_hash:
            raise ValueError(
                "manifest hash mismatch: state was saved for a different manifest "
                f"({state.get('manifest_hash')!r} != {expected_hash!r})"
            )
        if "data_seed" in state and int(state["data_seed"]) != self.seed:
            raise ValueError(
                f"data seed mismatch: state={state['data_seed']} loader={self.seed}"
            )
        if "context_length" in state and int(state["context_length"]) != self.context_length:
            raise ValueError(
                "context_length mismatch: "
                f"state={state['context_length']} loader={self.context_length}"
            )
        if "micro_batch" in state and int(state["micro_batch"]) != self.micro_batch:
            raise ValueError(
                f"micro_batch mismatch: state={state['micro_batch']} "
                f"loader={self.micro_batch}"
            )
        if "grad_accum" in state and int(state["grad_accum"]) != self.grad_accum:
            raise ValueError(
                f"grad_accum mismatch: state={state['grad_accum']} "
                f"loader={self.grad_accum}"
            )
        if "total_windows" in state and int(state["total_windows"]) != self.total_windows:
            raise ValueError(
                "total_windows mismatch: "
                f"state={state['total_windows']} loader={self.total_windows}"
            )
        if "cursor_steps" not in state:
            raise ValueError("loader state missing cursor_steps")
        cursor_steps = int(state["cursor_steps"])
        if cursor_steps < 0:
            raise ValueError("cursor_steps must be >= 0")
        if "windows_consumed" in state:
            windows_consumed = int(state["windows_consumed"])
        else:
            windows_consumed = cursor_steps * self.windows_per_step
        if windows_consumed < 0:
            raise ValueError("windows_consumed must be >= 0")
        if windows_consumed % self.windows_per_step != 0:
            raise ValueError(
                "state is not at an optimizer-step boundary: windows_consumed "
                f"{windows_consumed} is not divisible by "
                f"micro_batch*grad_accum={self.windows_per_step}"
            )
        if windows_consumed != cursor_steps * self.windows_per_step:
            raise ValueError(
                "state cursor_steps and windows_consumed are inconsistent"
            )
        epoch, offset = divmod(windows_consumed, self.total_windows)
        if "epoch" in state and int(state["epoch"]) != epoch:
            raise ValueError(
                f"state epoch {state['epoch']} inconsistent with epoch {epoch}"
            )
        self.cursor_steps = cursor_steps
        self.windows_consumed = windows_consumed
        self.epoch = epoch
        self.epoch_offset = offset
        self.epoch_perm = self._perm_for_epoch(epoch)


class ChunkedBatchLoader:
    """Deterministic loader over an ordered list of prepared chunk manifests.

    Windows are concatenated in chunk order (global indices map to chunk 0's
    windows first, then chunk 1, ...), permuted deterministically per epoch
    without replacement, and state restore is exact at optimizer-step
    boundaries. Chunk manifests must agree on tokenizer/vocab/dtype/dataset and
    on the single fixed doc-hash validation shard; document offsets must be
    contiguous in the listed order.
    """

    COMPAT_FIELDS = (
        "dtype",
        "vocab_size",
        "eos_token_id",
        "tokenizer_hash",
        "dataset",
        "dataset_config",
        "split",
        "text_field",
        "val_hash_rate",
    )

    def __init__(
        self,
        manifests: list,
        context_length: int,
        micro_batch: int,
        grad_accum: int,
        seed: int,
        *,
        verify: bool = True,
    ) -> None:
        if not manifests:
            raise ValueError("chunk list must be non-empty")
        if context_length < 1:
            raise ValueError("context_length must be >= 1")
        if micro_batch < 1 or grad_accum < 1:
            raise ValueError("micro_batch and grad_accum must be >= 1")
        loaded: list[ShardManifest] = []
        for item in manifests:
            if isinstance(item, ShardManifest):
                if verify:
                    verify_manifest_files(item.data, item.base_dir)
                loaded.append(item)
            else:
                loaded.append(ShardManifest.from_file(str(item), verify=verify))
        self.manifests = loaded
        first = loaded[0]
        for index, manifest in enumerate(loaded[1:], 1):
            for field in self.COMPAT_FIELDS:
                if manifest.data.get(field) != first.data.get(field):
                    raise ValueError(
                        f"chunk {index} {field} {manifest.data.get(field)!r} != "
                        f"chunk 0 {first.data.get(field)!r}"
                    )
        first_val = first.data.get("val_shard")
        if first_val is None:
            raise ValueError("chunk 0 has no validation shard; chunks need one fixed val shard")
        for index, manifest in enumerate(loaded[1:], 1):
            val = manifest.data.get("val_shard")
            if val is None:
                raise ValueError(f"chunk {index} has no validation shard")
            if val.get("tokens") != first_val.get("tokens") or val.get(
                "sha256"
            ) != first_val.get("sha256"):
                raise ValueError(
                    f"chunk {index} validation shard differs from chunk 0; "
                    "validation shard must be fixed for all chunks/runs"
                )
        # Validate document offsets are ordered and contiguous when recorded.
        if all("document_offset" in m.data for m in loaded):
            previous_end = None
            for index, manifest in enumerate(loaded):
                start = int(manifest.data["document_offset"])
                end = int(manifest.data["resume_state"]["docs_seen"])
                if end < start:
                    raise ValueError(
                        f"chunk {index} docs_seen {end} < document_offset {start}"
                    )
                if previous_end is not None and start != previous_end:
                    raise ValueError(
                        f"chunk {index} document_offset {start} is not contiguous "
                        f"with previous chunk end {previous_end}"
                    )
                previous_end = end

        self.context_length = int(context_length)
        self.micro_batch = int(micro_batch)
        self.grad_accum = int(grad_accum)
        self.seed = int(seed)
        self.windows_per_step = self.micro_batch * self.grad_accum

        self.chunks = []
        global_active: list[tuple[int, int, int]] = []
        global_offsets = [0]
        running = 0
        for chunk_index, manifest in enumerate(loaded):
            train_shards = MMapShards(manifest, "train", verify=False)
            counts = train_shards.window_counts(self.context_length)
            active, offsets = ShardedBatchLoader._build_index(counts)
            self.chunks.append(
                {
                    "manifest": manifest,
                    "train_shards": train_shards,
                    "window_counts": counts,
                    "active": active,
                    "offsets": offsets,
                }
            )
            for shard_index, count in active:
                global_active.append((chunk_index, shard_index, count))
                running += count
                global_offsets.append(running)
        self.total_windows = running
        if self.total_windows < 1:
            raise ValueError("chunk train shards are too small for one context window")
        self._active = global_active
        self._offsets = global_offsets

        self.val_shards = MMapShards(first, "val", verify=False)
        self.val_window_counts = self.val_shards.window_counts(self.context_length)
        self._val_active, self._val_offsets = ShardedBatchLoader._build_index(
            self.val_window_counts
        )
        self.val_total_windows = sum(self.val_window_counts)

        self.epoch = 0
        self.epoch_perm = self._perm_for_epoch(0)
        self.epoch_offset = 0
        self.windows_consumed = 0
        self.cursor_steps = 0
        self.val_cursor = 0

    @property
    def manifest_hash(self) -> str:
        payload = {
            "chunks": [manifest.manifest_hash for manifest in self.manifests]
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    @property
    def chunk_hashes(self) -> list[str]:
        return [manifest.manifest_hash for manifest in self.manifests]

    def _perm_for_epoch(self, epoch: int) -> np.ndarray:
        generator = np.random.Generator(np.random.PCG64(self.seed + int(epoch)))
        return generator.permutation(self.total_windows)

    @staticmethod
    def _locate(offsets: list[int], global_index: int):
        if global_index < 0 or global_index >= offsets[-1]:
            raise IndexError(f"window index {global_index} out of range")
        active_index = bisect.bisect_right(offsets, global_index) - 1
        local_index = global_index - offsets[active_index]
        return active_index, local_index

    def _train_window(self, global_index: int):
        active_index, local_index = self._locate(self._offsets, global_index)
        chunk_index, shard_index, _ = self._active[active_index]
        return self.chunks[chunk_index]["train_shards"].get_window(
            shard_index, local_index, self.context_length
        )

    def _val_window(self, global_index: int):
        if self.val_total_windows < 1:
            raise ValueError("manifest has no validation windows")
        active_index, local_index = self._locate(self._val_offsets, global_index)
        shard_index, _ = self._val_active[active_index]
        return self.val_shards.get_window(
            shard_index, local_index, self.context_length
        )

    def _batch_from_indices(self, indices, *, split: str):
        xs = []
        ys = []
        window_fn = self._train_window if split == "train" else self._val_window
        for global_index in indices:
            x, y = window_fn(global_index)
            xs.append(np.asarray(x))
            ys.append(np.asarray(y))
        x_arr = np.stack(xs).astype(np.int64)
        y_arr = np.stack(ys).astype(np.int64)
        return torch.from_numpy(x_arr), torch.from_numpy(y_arr)

    def _draw_train_indices(self, count: int) -> list[int]:
        indices: list[int] = []
        for _ in range(count):
            if self.epoch_offset >= self.total_windows:
                self.epoch += 1
                self.epoch_perm = self._perm_for_epoch(self.epoch)
                self.epoch_offset = 0
            indices.append(int(self.epoch_perm[self.epoch_offset]))
            self.epoch_offset += 1
            self.windows_consumed += 1
        return indices

    def next_optimizer_step(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        micro_batches = []
        for _ in range(self.grad_accum):
            indices = self._draw_train_indices(self.micro_batch)
            micro_batches.append(self._batch_from_indices(indices, split="train"))
        self.cursor_steps += 1
        if self.cursor_steps != self.windows_consumed // self.windows_per_step:
            raise RuntimeError("internal cursor accounting mismatch")
        return micro_batches

    def reset_val(self) -> None:
        self.val_cursor = 0

    def next_val_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.val_total_windows < 1:
            raise ValueError("manifest has no validation windows")
        indices: list[int] = []
        for _ in range(self.micro_batch):
            if self.val_cursor >= self.val_total_windows:
                self.val_cursor = 0
            indices.append(self.val_cursor)
            self.val_cursor += 1
        return self._batch_from_indices(indices, split="val")

    def set_micro_batch(self, micro_batch: int, grad_accum: int) -> None:
        micro_batch = int(micro_batch)
        grad_accum = int(grad_accum)
        if micro_batch < 1 or grad_accum < 1:
            raise ValueError("micro_batch and grad_accum must be >= 1")
        if micro_batch * grad_accum != self.windows_per_step:
            raise ValueError(
                "micro_batch * grad_accum must stay unchanged "
                f"({micro_batch}*{grad_accum} != {self.windows_per_step})"
            )
        self.micro_batch = micro_batch
        self.grad_accum = grad_accum

    def state_dict(self) -> dict:
        epoch, offset = divmod(self.windows_consumed, self.total_windows)
        return {
            "epoch": epoch,
            "epoch_offset": offset,
            "cursor_steps": self.cursor_steps,
            "windows_consumed": self.windows_consumed,
            "data_seed": self.seed,
            "manifest_hash": self.manifest_hash,
            "chunk_hashes": self.chunk_hashes,
            "context_length": self.context_length,
            "micro_batch": self.micro_batch,
            "grad_accum": self.grad_accum,
            "total_windows": self.total_windows,
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("loader state must be a dict")
        expected_hash = self.manifest_hash
        if state.get("manifest_hash") != expected_hash:
            raise ValueError(
                "manifest hash mismatch: state was saved for different chunks "
                f"({state.get('manifest_hash')!r} != {expected_hash!r})"
            )
        if "chunk_hashes" in state and list(state["chunk_hashes"]) != self.chunk_hashes:
            raise ValueError("chunk_hashes mismatch: chunk order/content changed")
        if "data_seed" in state and int(state["data_seed"]) != self.seed:
            raise ValueError(
                f"data seed mismatch: state={state['data_seed']} loader={self.seed}"
            )
        if "context_length" in state and int(state["context_length"]) != self.context_length:
            raise ValueError(
                "context_length mismatch: "
                f"state={state['context_length']} loader={self.context_length}"
            )
        if "micro_batch" in state and int(state["micro_batch"]) != self.micro_batch:
            raise ValueError(
                f"micro_batch mismatch: state={state['micro_batch']} loader={self.micro_batch}"
            )
        if "grad_accum" in state and int(state["grad_accum"]) != self.grad_accum:
            raise ValueError(
                f"grad_accum mismatch: state={state['grad_accum']} loader={self.grad_accum}"
            )
        if "total_windows" in state and int(state["total_windows"]) != self.total_windows:
            raise ValueError(
                "total_windows mismatch: "
                f"state={state['total_windows']} loader={self.total_windows}"
            )
        if "cursor_steps" not in state:
            raise ValueError("loader state missing cursor_steps")
        cursor_steps = int(state["cursor_steps"])
        if cursor_steps < 0:
            raise ValueError("cursor_steps must be >= 0")
        if "windows_consumed" in state:
            windows_consumed = int(state["windows_consumed"])
        else:
            windows_consumed = cursor_steps * self.windows_per_step
        if windows_consumed < 0:
            raise ValueError("windows_consumed must be >= 0")
        if windows_consumed % self.windows_per_step != 0:
            raise ValueError(
                "state is not at an optimizer-step boundary: windows_consumed "
                f"{windows_consumed} is not divisible by "
                f"micro_batch*grad_accum={self.windows_per_step}"
            )
        if windows_consumed != cursor_steps * self.windows_per_step:
            raise ValueError(
                "state cursor_steps and windows_consumed are inconsistent"
            )
        epoch, offset = divmod(windows_consumed, self.total_windows)
        if "epoch" in state and int(state["epoch"]) != epoch:
            raise ValueError(
                f"state epoch {state['epoch']} inconsistent with epoch {epoch}"
            )
        self.cursor_steps = cursor_steps
        self.windows_consumed = windows_consumed
        self.epoch = epoch
        self.epoch_offset = offset
        self.epoch_perm = self._perm_for_epoch(epoch)


def copy_shards_local(manifest, src_dir: str, dst_dir: str) -> dict:
    """Copy every shard plus manifest from ``src_dir`` to ``dst_dir``.

    Verifies byte size and sha256 while streaming each file; writes through a
    temp file and atomically replaces the destination only after verification.
    """
    manifest_path = None
    if isinstance(manifest, ShardManifest):
        data = manifest.data
        manifest_path = manifest.path
    elif isinstance(manifest, dict):
        validate_manifest(manifest)
        data = manifest
    else:
        manifest_path = os.path.abspath(str(manifest))
        data = read_manifest(manifest_path)
    if not src_dir:
        raise ValueError("src_dir is required")
    os.makedirs(dst_dir, exist_ok=True)
    entries = list(data["shards"])
    if data["val_shard"] is not None:
        entries.append(data["val_shard"])
    copied: list[str] = []
    for entry in entries:
        src = os.path.join(src_dir, entry["path"])
        dst = os.path.join(dst_dir, entry["path"])
        if not os.path.isfile(src):
            raise FileNotFoundError(f"missing source shard {src}")
        actual_size = os.path.getsize(src)
        if actual_size != entry["bytes"]:
            raise ValueError(
                f"source shard {src} size {actual_size} != manifest bytes "
                f"{entry['bytes']}"
            )
        parent = os.path.dirname(dst) or "."
        os.makedirs(parent, exist_ok=True)
        tmp = f"{dst}.tmp.{os.getpid()}"
        digest = hashlib.sha256()
        written = 0
        try:
            with open(src, "rb") as fin, open(tmp, "wb") as fout:
                while True:
                    chunk = fin.read(1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
                    written += len(chunk)
                    fout.write(chunk)
                fout.flush()
                os.fsync(fout.fileno())
            if written != entry["bytes"]:
                raise ValueError(
                    f"copy size mismatch for {entry['path']}: {written} != "
                    f"{entry['bytes']}"
                )
            actual_hash = digest.hexdigest()
            if actual_hash != entry["sha256"]:
                raise ValueError(
                    f"copy sha256 mismatch for {entry['path']}: "
                    f"{actual_hash} != {entry['sha256']}"
                )
            os.replace(tmp, dst)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        copied.append(entry["path"])

    dst_manifest = os.path.join(dst_dir, MANIFEST_NAME)
    if manifest_path is not None and os.path.isfile(manifest_path):
        with open(manifest_path, "rb") as handle:
            manifest_bytes = handle.read()
        atomic_write_bytes(dst_manifest, manifest_bytes)
    else:
        atomic_write_json(dst_manifest, data)
    return {"copied": copied, "manifest": dst_manifest, "dst_dir": dst_dir}


def _cli_verify(path: str) -> ShardManifest:
    manifest = ShardManifest.from_file(os.path.abspath(path), verify=True)
    print(
        f"[verify] manifest ok: {manifest.path} | train {manifest.train_tokens:,} "
        f"tokens in {len(manifest.data['shards'])} shards | val "
        f"{manifest.val_tokens:,} tokens | dtype {manifest.dtype_name} | "
        f"vocab {manifest.vocab_size} | eos {manifest.eos_token_id}"
    )
    return manifest


def _cli_copy(manifest_path: str, src_dir: str | None, dst_dir: str) -> ShardManifest:
    manifest_path = os.path.abspath(manifest_path)
    if src_dir is None:
        src_dir = os.path.dirname(manifest_path) or "."
    result = copy_shards_local(manifest_path, src_dir, dst_dir)
    local_path = os.path.join(dst_dir, MANIFEST_NAME)
    manifest = ShardManifest.from_file(local_path, verify=True)
    print(
        f"[copy] copied {len(result['copied'])} files -> {dst_dir} | "
        f"train {manifest.train_tokens:,} tokens in "
        f"{len(manifest.data['shards'])} shards | val {manifest.val_tokens:,} "
        "tokens | hashes verified"
    )
    return manifest


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--manifest", required=True)
    copy_parser = subparsers.add_parser("copy")
    copy_parser.add_argument("--manifest", required=True)
    copy_parser.add_argument("--src", default=None)
    copy_parser.add_argument("--dst", required=True)
    args = parser.parse_args(argv)
    if args.command == "verify":
        return _cli_verify(args.manifest)
    if args.command == "copy":
        return _cli_copy(args.manifest, args.src, args.dst)
    raise SystemExit(f"unknown command {args.command!r}")


if __name__ == "__main__":
    main()