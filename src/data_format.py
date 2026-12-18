"""Shared constants and helpers for the prepared shard/manifest format."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
DTYPE_NAMES = ("uint16", "uint32")
VALID_STATUS = ("in_progress", "complete")
DEFAULT_VOCAB_SIZE = 8192
DEFAULT_EOS_TOKEN = "<|endoftext|>"
DEFAULT_EOS_TOKEN_ID = DEFAULT_VOCAB_SIZE - 1


def resolve_dtype(dtype: str, vocab_size: int) -> str:
    """Resolve ``auto``/explicit dtype and enforce the uint16 vocab bound."""
    if vocab_size < 1:
        raise ValueError("vocab_size must be >= 1")
    if dtype == "auto":
        return "uint16" if vocab_size <= 65535 else "uint32"
    if dtype == "uint16":
        if vocab_size > 65535:
            raise ValueError(
                f"vocab_size {vocab_size} does not fit uint16 (max 65535); "
                "use --dtype uint32 or auto"
            )
        return "uint16"
    if dtype == "uint32":
        return "uint32"
    raise ValueError(f"unknown dtype {dtype!r}; expected auto, uint16 or uint32")


def numpy_dtype(dtype_name: str) -> np.dtype:
    """Little-endian numpy dtype for a manifest dtype name."""
    if dtype_name == "uint16":
        return np.dtype("<u2")
    if dtype_name == "uint32":
        return np.dtype("<u4")
    raise ValueError(f"unknown dtype name {dtype_name!r}")


def dtype_itemsize(dtype_name: str) -> int:
    return int(numpy_dtype(dtype_name).itemsize)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: str, data: bytes) -> None:
    """Write bytes via temp file + fsync + os.replace."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        try:
            dir_fd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_json(path: str, payload: dict) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def write_shard(path: str, tokens, dtype_name: str) -> dict:
    """Atomically write token ids as little-endian uint16/uint32.

    Returns metadata (without ``path``): ``tokens``, ``bytes``, ``sha256``.
    """
    np_dtype = numpy_dtype(dtype_name)
    values = np.asarray(tokens, dtype=np.int64)
    if values.ndim != 1:
        values = values.reshape(-1)
    max_value = 65535 if dtype_name == "uint16" else 4294967295
    if values.size:
        low = int(values.min())
        high = int(values.max())
        if low < 0 or high > max_value:
            raise ValueError(
                f"token id {high if high > max_value else low} does not fit "
                f"{dtype_name}"
            )
    array = values.astype(np_dtype)
    data = array.tobytes(order="C")
    atomic_write_bytes(path, data)
    return {
        "tokens": int(array.size),
        "bytes": len(data),
        "sha256": sha256_bytes(data),
    }


def _validate_shard_entry(entry: dict, dtype_name: str, *, label: str) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{label} entry must be a dict")
    for key in ("path", "tokens", "bytes", "sha256"):
        if key not in entry:
            raise ValueError(f"{label} entry missing {key!r}")
    if not isinstance(entry["path"], str) or not entry["path"]:
        raise ValueError(f"{label} path must be a non-empty string")
    if not isinstance(entry["tokens"], int) or entry["tokens"] < 0:
        raise ValueError(f"{label} tokens must be a non-negative int")
    if not isinstance(entry["bytes"], int) or entry["bytes"] < 0:
        raise ValueError(f"{label} bytes must be a non-negative int")
    if entry["bytes"] != entry["tokens"] * dtype_itemsize(dtype_name):
        raise ValueError(
            f"{label} bytes {entry['bytes']} != tokens {entry['tokens']} * itemsize"
        )
    digest = entry["sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"{label} sha256 must be a 64-char hex string")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError(f"{label} sha256 is not hex") from exc


def validate_manifest(manifest: dict) -> None:
    required = (
        "format_version",
        "dtype",
        "vocab_size",
        "eos_token_id",
        "tokenizer_hash",
        "dataset",
        "dataset_config",
        "split",
        "seed",
        "train_tokens",
        "val_tokens",
        "shards",
        "val_shard",
        "status",
        "resume_state",
        "created_at",
    )
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    for key in required:
        if key not in manifest:
            raise ValueError(f"manifest missing required field {key!r}")
    if manifest["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"unsupported manifest format_version {manifest['format_version']!r} "
            f"(expected {FORMAT_VERSION})"
        )
    dtype = manifest["dtype"]
    if dtype not in DTYPE_NAMES:
        raise ValueError(f"invalid manifest dtype {dtype!r}")
    if not isinstance(manifest["vocab_size"], int) or manifest["vocab_size"] < 1:
        raise ValueError("vocab_size must be a positive int")
    if not isinstance(manifest["eos_token_id"], int) or manifest["eos_token_id"] < 0:
        raise ValueError("eos_token_id must be a non-negative int")
    if not isinstance(manifest["tokenizer_hash"], str) or not manifest["tokenizer_hash"]:
        raise ValueError("tokenizer_hash must be a non-empty string")
    if not isinstance(manifest["shards"], list):
        raise ValueError("shards must be a list")
    for index, entry in enumerate(manifest["shards"]):
        _validate_shard_entry(entry, dtype, label=f"shards[{index}]")
    if manifest["val_shard"] is not None:
        _validate_shard_entry(manifest["val_shard"], dtype, label="val_shard")
    if manifest["status"] not in VALID_STATUS:
        raise ValueError(f"invalid status {manifest['status']!r}")
    if not isinstance(manifest["resume_state"], dict):
        raise ValueError("resume_state must be a dict")
    for key in ("docs_seen", "train_tokens", "val_tokens"):
        if key not in manifest["resume_state"]:
            raise ValueError(f"resume_state missing {key!r}")
    if manifest["train_tokens"] != sum(s["tokens"] for s in manifest["shards"]):
        raise ValueError("manifest train_tokens does not equal sum of shard tokens")
    val_tokens = 0 if manifest["val_shard"] is None else manifest["val_shard"]["tokens"]
    if manifest["val_tokens"] != val_tokens:
        raise ValueError("manifest val_tokens does not equal val_shard tokens")
    if manifest["resume_state"]["train_tokens"] != manifest["train_tokens"]:
        raise ValueError("resume_state.train_tokens is inconsistent")
    if manifest["resume_state"]["val_tokens"] != manifest["val_tokens"]:
        raise ValueError("resume_state.val_tokens is inconsistent")
    # Stage 6 optional chunk/source metadata (backwards compatible when absent).
    if "document_offset" in manifest:
        value = manifest["document_offset"]
        if not isinstance(value, int) or value < 0:
            raise ValueError("document_offset must be a non-negative int")
    if "text_field" in manifest:
        value = manifest["text_field"]
        if not isinstance(value, str) or not value:
            raise ValueError("text_field must be a non-empty string")
    if "val_fixed" in manifest and not isinstance(manifest["val_fixed"], bool):
        raise ValueError("val_fixed must be a bool")
    if "val_hash_rate" in manifest:
        value = manifest["val_hash_rate"]
        if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError("val_hash_rate must be in [0, 1]")
    if manifest.get("shard_range") is not None:
        pair = manifest["shard_range"]
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(v, int) for v in pair)
            or pair[0] < 0
            or pair[1] <= pair[0]
        ):
            raise ValueError("shard_range must be [start, end] with 0 <= start < end")


def read_manifest(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupt manifest JSON at {path}: {exc}") from exc
    validate_manifest(manifest)
    return manifest


def compute_manifest_hash(manifest: dict) -> str:
    """Data-identity hash: shards + dtype/vocab/tokenizer metadata.

    Status, timestamps and resume counters are excluded so exact-resume checks
    stay valid across manifest rewrites.
    """
    val = manifest["val_shard"]
    payload = {
        "format_version": manifest["format_version"],
        "dtype": manifest["dtype"],
        "vocab_size": manifest["vocab_size"],
        "eos_token_id": manifest["eos_token_id"],
        "tokenizer_hash": manifest["tokenizer_hash"],
        "dataset": manifest["dataset"],
        "dataset_config": manifest["dataset_config"],
        "split": manifest["split"],
        "seed": manifest["seed"],
        "shards": [
            [s["path"], s["tokens"], s["sha256"]] for s in manifest["shards"]
        ],
        "val_shard": None
        if val is None
        else [val["path"], val["tokens"], val["sha256"]],
    }
    for optional_key in (
        "document_offset",
        "text_field",
        "val_fixed",
        "val_hash_rate",
        "shard_range",
    ):
        if optional_key in manifest:
            payload[optional_key] = manifest[optional_key]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def verify_manifest_files(manifest: dict, base_dir: str) -> None:
    """Verify every referenced shard exists with the right size and sha256."""
    entries = [("shard", entry) for entry in manifest["shards"]]
    if manifest["val_shard"] is not None:
        entries.append(("val_shard", manifest["val_shard"]))
    for kind, entry in entries:
        full = os.path.join(base_dir, entry["path"])
        if not os.path.isfile(full):
            raise FileNotFoundError(f"missing {kind} file: {full}")
        actual_bytes = os.path.getsize(full)
        if actual_bytes != entry["bytes"]:
            raise ValueError(
                f"{kind} {entry['path']} size {actual_bytes} != manifest bytes "
                f"{entry['bytes']}"
            )
        actual_hash = sha256_file(full)
        if actual_hash != entry["sha256"]:
            raise ValueError(
                f"{kind} {entry['path']} sha256 mismatch: "
                f"{actual_hash} != manifest {entry['sha256']}"
            )
        expected_bytes = entry["tokens"] * dtype_itemsize(manifest["dtype"])
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"{kind} {entry['path']} size {actual_bytes} != "
                f"{entry['tokens']} * itemsize {expected_bytes}"
            )