"""Stream FineWeb-Edu into uint16 sharded token files with a resumable manifest.

Implements PLAN_COLAB.md item 11 plus append-on-larger-target support:
re-running with a larger ``--max-tokens`` appends new train shards while
leaving all existing train shards and the validation shard byte-identical.

Examples:
    python -m src.prepare_data --tokenizer-path tokenizer.json \\
        --out-dir /content/drive/MyDrive/our_llm/data \\
        --max-tokens 1300000000 --val-tokens 10000000
    python -m src.prepare_data --tokenizer-path tokenizer.json \\
        --out-dir /tmp/data --max-tokens 200000 --val-tokens 20000 --limit-docs 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from array import array
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_format import (
    DEFAULT_EOS_TOKEN,
    DTYPE_NAMES,
    FORMAT_VERSION,
    MANIFEST_NAME,
    atomic_write_bytes,
    atomic_write_json,
    dtype_itemsize,
    numpy_dtype,
    read_manifest,
    resolve_dtype,
    sha256_file,
    validate_manifest,
    verify_manifest_files,
    write_shard,
)

VAL_HASH_MOD = 10000
DEFAULT_VAL_HASH_RATE = 0.01


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _typecode(dtype_name: str) -> str:
    code = "H" if dtype_name == "uint16" else "I"
    if array(code).itemsize != dtype_itemsize(dtype_name):
        raise RuntimeError(
            f"array typecode {code!r} has itemsize {array(code).itemsize}, "
            f"expected {dtype_itemsize(dtype_name)}"
        )
    return code


def _new_buffer(dtype_name: str):
    return array(_typecode(dtype_name))


def _buffer_from_file(path: str, dtype_name: str, expected_tokens: int):
    raw = np.fromfile(path, dtype=numpy_dtype(dtype_name))
    if raw.size != expected_tokens:
        raise ValueError(
            f"val shard {path} has {raw.size} tokens, manifest says {expected_tokens}"
        )
    buffer = _new_buffer(dtype_name)
    buffer.frombytes(raw.astype(numpy_dtype(dtype_name), copy=False).tobytes())
    return buffer


def assign_split(doc_id: str, val_ratio: float = DEFAULT_VAL_HASH_RATE) -> str:
    """Deterministic train/val split by SHA-1 hash of the document id."""
    if val_ratio <= 0.0:
        return "train"
    if val_ratio >= 1.0:
        return "val"
    digest = hashlib.sha1(str(doc_id).encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % VAL_HASH_MOD
    threshold = int(round(val_ratio * VAL_HASH_MOD))
    return "val" if bucket < threshold else "train"


def encode_document(text: str, tokenizer, eos_id: int) -> list[int]:
    """Encode one document and append exactly one EOS id."""
    ids = list(tokenizer.encode(text))
    ids.append(int(eos_id))
    return ids


# --- tokenizer adapters ------------------------------------------------------


class HFTokenizerAdapter:
    kind = "hf"

    def __init__(
        self,
        path: str,
        *,
        expected_vocab_size: int | None = None,
        eos_token_id: int | None = None,
        eos_token: str = DEFAULT_EOS_TOKEN,
    ) -> None:
        from tokenizers import Tokenizer

        if not path:
            raise ValueError("--tokenizer-path is required for --tokenizer hf")
        self.path = path
        self.tokenizer = Tokenizer.from_file(path)
        self.vocab_size = len(self.tokenizer.get_vocab())
        if expected_vocab_size is not None and self.vocab_size != expected_vocab_size:
            raise ValueError(
                f"tokenizer {path} has vocab_size {self.vocab_size}, "
                f"but --vocab-size is {expected_vocab_size}"
            )
        eos = (
            int(eos_token_id)
            if eos_token_id is not None
            else self.tokenizer.token_to_id(eos_token)
        )
        if eos is None:
            raise ValueError(f"tokenizer {path} has no special token {eos_token!r}")
        if not 0 <= eos < self.vocab_size:
            raise ValueError(
                f"eos_token_id {eos} out of range for vocab_size {self.vocab_size}"
            )
        self.eos_id = eos
        self.tokenizer_hash = sha256_file(path)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        encodings = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        return [encoding.ids for encoding in encodings]


class RepoBPEAdapter:
    kind = "repo-bpe"

    def __init__(
        self,
        path: str,
        *,
        expected_vocab_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        from src.tokenizer import Tokenizer

        if not path:
            raise ValueError(
                "--tokenizer-path is required for --tokenizer repo-bpe "
                "(readable vocab.json path)"
            )
        self.path = path
        self.tokenizer = Tokenizer()
        self.tokenizer.load_vocab(path)
        base_vocab = 256 + len(self.tokenizer.map_replace)
        if eos_token_id is None:
            eos = base_vocab
        else:
            eos = int(eos_token_id)
            if eos < base_vocab:
                raise ValueError(
                    f"repo-bpe eos_token_id {eos} collides with token ids "
                    f"0..{base_vocab - 1}; choose a new id >= {base_vocab}"
                )
        self.eos_id = eos
        self.vocab_size = max(base_vocab, eos + 1)
        if expected_vocab_size is not None and self.vocab_size != expected_vocab_size:
            raise ValueError(
                f"repo-bpe tokenizer has vocab_size {self.vocab_size}, "
                f"but --vocab-size is {expected_vocab_size}"
            )
        merges_path = path.replace(".json", "_merges.json")
        digest = hashlib.sha256()
        digest.update(open(path, "rb").read())
        if os.path.exists(merges_path):
            digest.update(open(merges_path, "rb").read())
        self.tokenizer_hash = digest.hexdigest()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode_fast(text)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self.tokenizer.encode_batch_fast(texts)


class TiktokenAdapter:
    kind = "tiktoken"

    def __init__(
        self,
        path: str | None,
        *,
        expected_vocab_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        try:
            import tiktoken
        except ImportError as exc:
            raise ValueError(
                "tiktoken is not installed; install it or use --tokenizer hf"
            ) from exc
        name = path or "gpt2"
        self.encoding = tiktoken.get_encoding(name)
        self.vocab_size = int(self.encoding.n_vocab)
        if expected_vocab_size is not None and self.vocab_size != expected_vocab_size:
            raise ValueError(
                f"tiktoken vocab_size {self.vocab_size} != --vocab-size "
                f"{expected_vocab_size}"
            )
        eos = (
            int(eos_token_id)
            if eos_token_id is not None
            else int(self.encoding.eot_token)
        )
        if not 0 <= eos < self.vocab_size:
            raise ValueError("tiktoken eos id out of range")
        self.eos_id = eos
        self.tokenizer_hash = f"tiktoken:{name}:{self.vocab_size}"

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode(text, disallowed_special=())

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]


def get_tokenizer(
    kind: str,
    path: str | None = None,
    *,
    vocab_size: int | None = None,
    eos_token_id: int | None = None,
    eos_token: str = DEFAULT_EOS_TOKEN,
):
    if kind == "hf":
        return HFTokenizerAdapter(
            path,
            expected_vocab_size=vocab_size,
            eos_token_id=eos_token_id,
            eos_token=eos_token,
        )
    if kind == "repo-bpe":
        return RepoBPEAdapter(
            path, expected_vocab_size=vocab_size, eos_token_id=eos_token_id
        )
    if kind == "tiktoken":
        return TiktokenAdapter(
            path, expected_vocab_size=vocab_size, eos_token_id=eos_token_id
        )
    raise ValueError(f"unknown tokenizer kind {kind!r}")


# --- document streaming ------------------------------------------------------


def _extract_document(record, index: int, text_field: str = "text") -> tuple[str, str]:
    if isinstance(record, dict):
        text = record.get(text_field)
        if text is None:
            raise ValueError(f"document {index} has no {text_field!r} field")
        doc_id = record.get("id") or record.get("url") or f"doc-{index}"
        return str(doc_id), str(text)
    if isinstance(record, (tuple, list)) and len(record) == 2:
        doc_id, text = record
        return str(doc_id), str(text)
    if isinstance(record, str):
        return f"doc-{index}", record
    raise ValueError(f"unsupported document record at {index}: {type(record)!r}")


def iter_documents(
    dataset_spec: dict,
    skip_docs: int = 0,
    *,
    documents=None,
    text_field: str | None = None,
):
    """Yield ``(index, doc_id, text)`` starting at original index ``skip_docs``."""
    skip_docs = max(0, int(skip_docs))
    field = text_field or dataset_spec.get("text_field", "text")
    if documents is not None:
        for index, record in enumerate(documents):
            if index < skip_docs:
                continue
            doc_id, text = _extract_document(record, index, field)
            yield index, doc_id, text
        return

    from datasets import load_dataset  # lazy: synthetic tests avoid datasets

    stream = load_dataset(
        dataset_spec["dataset"],
        name=dataset_spec.get("dataset_config"),
        split=dataset_spec.get("split", "train"),
        streaming=True,
    )
    index = 0
    if skip_docs:
        if hasattr(stream, "skip"):
            stream = stream.skip(skip_docs)
            index = skip_docs
        else:
            iterator = iter(stream)
            for _ in range(skip_docs):
                try:
                    next(iterator)
                except StopIteration:
                    return
            stream = iterator
            index = skip_docs
    for record in stream:
        doc_id, text = _extract_document(record, index, field)
        yield index, doc_id, text
        index += 1


def _batched_docs(iterator, limit_docs: int | None, batch_size: int):
    batch = []
    for index, doc_id, text in iterator:
        if limit_docs is not None and index >= limit_docs:
            break
        batch.append((index, doc_id, text))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


# --- main preparation --------------------------------------------------------


def _manifest_compat_fields(args, adapter, dtype_name: str) -> dict:
    shard_range = getattr(args, "shard_range", None)
    if shard_range is not None:
        shard_range = [int(shard_range[0]), int(shard_range[1])]
    return {
        "format_version": FORMAT_VERSION,
        "dtype": dtype_name,
        "vocab_size": adapter.vocab_size,
        "eos_token_id": adapter.eos_id,
        "tokenizer": adapter.kind,
        "tokenizer_hash": adapter.tokenizer_hash,
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "seed": args.seed,
        "text_field": getattr(args, "text_field", "text"),
        "document_offset": int(getattr(args, "skip_docs", 0) or 0),
        "val_fixed": bool(getattr(args, "val_from", None)),
        "val_hash_rate": float(
            getattr(args, "val_hash_rate", DEFAULT_VAL_HASH_RATE)
        ),
        "shard_range": shard_range,
    }


def _load_fixed_val_source(val_from: str) -> tuple[dict, str]:
    """Read a previously prepared manifest's validation shard entry + path."""
    source = os.path.abspath(val_from)
    if os.path.isdir(source):
        manifest_path = os.path.join(source, MANIFEST_NAME)
        source_dir = source
    else:
        manifest_path = source
        source_dir = os.path.dirname(source) or "."
    source_manifest = read_manifest(manifest_path)
    entry = source_manifest.get("val_shard")
    if entry is None:
        raise ValueError(
            f"val source {val_from!r} has no validation shard to reuse"
        )
    source_val_path = os.path.join(source_dir, entry["path"])
    if not os.path.isfile(source_val_path):
        raise FileNotFoundError(
            f"missing validation shard {source_val_path} referenced by {val_from!r}"
        )
    actual_size = os.path.getsize(source_val_path)
    if actual_size != entry["bytes"]:
        raise ValueError(
            f"val source {source_val_path} size {actual_size} != manifest bytes "
            f"{entry['bytes']}"
        )
    if sha256_file(source_val_path) != entry["sha256"]:
        raise ValueError(
            f"val source {source_val_path} sha256 mismatch with its manifest"
        )
    return entry, source_val_path


def prepare_dataset(
    args: argparse.Namespace,
    *,
    documents=None,
    tokenizer_adapter=None,
) -> dict:
    """Stream, tokenize, shard and manifest. Resumable and idempotent."""
    started_wall = time.perf_counter()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, MANIFEST_NAME)

    adapter = tokenizer_adapter or get_tokenizer(
        args.tokenizer,
        args.tokenizer_path,
        vocab_size=getattr(args, "vocab_size", None),
        eos_token_id=getattr(args, "eos_token_id", None),
    )
    vocab_size = adapter.vocab_size
    if not 0 <= adapter.eos_id < vocab_size:
        raise ValueError(
            f"eos_id {adapter.eos_id} out of range for vocab_size {vocab_size}"
        )
    if getattr(args, "vocab_size", None) is not None and tokenizer_adapter is not None:
        if args.vocab_size != vocab_size:
            raise ValueError(
                f"adapter vocab_size {vocab_size} != --vocab-size {args.vocab_size}"
            )
    dtype_name = resolve_dtype(args.dtype, vocab_size)
    compat = _manifest_compat_fields(args, adapter, dtype_name)

    val_from = getattr(args, "val_from", None)
    val_from_entry = None
    val_from_path = None
    if val_from:
        val_from_entry, val_from_path = _load_fixed_val_source(val_from)
        if val_from_entry["tokens"] * dtype_itemsize(dtype_name) != val_from_entry[
            "bytes"
        ]:
            raise ValueError(
                "fixed validation shard dtype/bytes do not match this run"
            )

    existing = os.path.exists(manifest_path)
    if existing and args.overwrite:
        for name in os.listdir(out_dir):
            if name == MANIFEST_NAME or name.endswith(".bin") or ".tmp." in name:
                os.remove(os.path.join(out_dir, name))
        existing = False
    if existing and not args.resume:
        raise SystemExit(
            f"{manifest_path} exists; resume is disabled (pass --overwrite to rebuild)"
        )

    target_val = int(args.val_tokens)
    if val_from_entry is not None and not existing:
        target_val = int(val_from_entry["tokens"])
    target_train = int(args.max_tokens)
    shard_range = getattr(args, "shard_range", None)
    shard_start = 0
    shard_end = None
    if shard_range is not None:
        shard_start, shard_end = int(shard_range[0]), int(shard_range[1])
        range_cap = (shard_end - shard_start) * int(args.shard_tokens)
        target_train = min(target_train, range_cap)
    docs_seen = int(getattr(args, "skip_docs", 0) or 0)
    last_doc_id = None
    processed_any = False
    processed_docs_count = 0
    last_processed_idx = -1
    manifest_dirty = False

    if existing:
        manifest = read_manifest(manifest_path)
        mismatches = {
            key: (manifest.get(key), value)
            for key, value in compat.items()
            if manifest.get(key) != value
        }
        if mismatches:
            detail = ", ".join(
                f"{key}: manifest={old!r} vs run={new!r}"
                for key, (old, new) in mismatches.items()
            )
            raise ValueError(f"manifest mismatch (use --overwrite to rebuild): {detail}")
        verify_manifest_files(manifest, out_dir)
        if val_from_entry is not None:
            existing_val = manifest.get("val_shard")
            if existing_val is None or (
                existing_val.get("tokens") != val_from_entry["tokens"]
                or existing_val.get("sha256") != val_from_entry["sha256"]
            ):
                raise ValueError(
                    "fixed validation source does not match existing manifest "
                    "val_shard"
                )
        target_val = int(manifest.get("target_val_tokens", manifest["val_tokens"]))
        if int(args.val_tokens) != target_val:
            print(
                f"[prepare] keeping existing validation target {target_val:,} "
                f"(requested {int(args.val_tokens):,}); validation shard is fixed"
            )
        if (
            manifest["status"] == "complete"
            and manifest["train_tokens"] >= target_train
            and manifest["val_tokens"] >= target_val
        ):
            print(
                f"[prepare] already complete: {manifest['train_tokens']:,} train tokens, "
                f"{manifest['val_tokens']:,} val tokens -> {manifest_path}"
            )
            return manifest
        docs_seen = int(manifest["resume_state"]["docs_seen"])
        last_doc_id = manifest["resume_state"].get("last_doc_id")
        last_processed_idx = docs_seen - 1
        if manifest.get("target_train_tokens") != target_train:
            manifest["target_train_tokens"] = target_train
            manifest_dirty = True
        if manifest.get("target_val_tokens") != target_val:
            manifest["target_val_tokens"] = target_val
            manifest_dirty = True
        manifest["status"] = (
            "complete"
            if manifest["train_tokens"] >= target_train
            and manifest["val_tokens"] >= target_val
            else "in_progress"
        )
        print(
            f"[prepare] resume from doc {docs_seen:,} | train {manifest['train_tokens']:,} "
            f"| val {manifest['val_tokens']:,} | shards {len(manifest['shards'])}"
        )
    else:
        manifest = {
            **compat,
            "seed": args.seed,
            "shard_tokens": int(args.shard_tokens),
            "target_train_tokens": target_train,
            "target_val_tokens": target_val,
            "train_tokens": 0,
            "val_tokens": 0,
            "shards": [],
            "val_shard": None,
            "status": "in_progress",
            "resume_state": {
                "docs_seen": docs_seen,
                "last_doc_id": None,
                "train_tokens": 0,
                "val_tokens": 0,
            },
            "created_at": _now(),
            "updated_at": _now(),
        }
        if val_from_entry is not None:
            dst_val = os.path.join(out_dir, "val.bin")
            with open(val_from_path, "rb") as handle:
                atomic_write_bytes(dst_val, handle.read())
            manifest["val_shard"] = {
                "path": "val.bin",
                "tokens": int(val_from_entry["tokens"]),
                "bytes": int(val_from_entry["bytes"]),
                "sha256": val_from_entry["sha256"],
            }
            manifest["val_tokens"] = int(val_from_entry["tokens"])
            manifest["resume_state"]["val_tokens"] = int(val_from_entry["tokens"])
        validate_manifest(manifest)
        atomic_write_json(manifest_path, manifest)
        print(f"[prepare] starting fresh manifest -> {manifest_path}")
        if val_from_entry is not None:
            print(
                f"[prepare] reusing fixed validation shard "
                f"({val_from_entry['tokens']:,} tokens, sha256 "
                f"{val_from_entry['sha256'][:12]}...) from {val_from}"
            )

    if manifest_dirty:
        manifest["updated_at"] = _now()
        validate_manifest(manifest)
        atomic_write_json(manifest_path, manifest)

    train_committed = int(manifest["train_tokens"])
    val_tokens = int(manifest["val_tokens"])
    start_train_tokens = int(manifest["train_tokens"])
    start_val_tokens = int(manifest["val_tokens"])
    train_buffer = _new_buffer(dtype_name)
    val_buffer = _new_buffer(dtype_name)
    if manifest["val_shard"] is not None and val_tokens < target_val:
        val_buffer = _buffer_from_file(
            os.path.join(out_dir, manifest["val_shard"]["path"]),
            dtype_name,
            val_tokens,
        )
    val_dirty = False

    def commit(committed_docs_seen: int, committed_last_doc_id, *, force: bool = False):
        nonlocal train_buffer, train_committed, val_dirty
        wrote = False
        if len(train_buffer) > 0:
            index = shard_start + len(manifest["shards"])
            if shard_end is not None and index >= shard_end:
                raise ValueError(
                    f"shard range [{shard_start}, {shard_end}) exhausted; "
                    "lower --max-tokens or widen --shard-range"
                )
            rel = f"train_{index:04d}.bin"
            meta = write_shard(os.path.join(out_dir, rel), train_buffer, dtype_name)
            manifest["shards"].append({"path": rel, **meta})
            train_committed += len(train_buffer)
            manifest["train_tokens"] = train_committed
            train_buffer = _new_buffer(dtype_name)
            wrote = True
            print(
                f"[prepare] wrote {rel}: {meta['tokens']:,} tokens "
                f"(sha256 {meta['sha256'][:12]}...) total {train_committed:,}"
            )
        if val_dirty:
            if val_tokens > 0:
                rel = "val.bin"
                meta = write_shard(os.path.join(out_dir, rel), val_buffer, dtype_name)
                manifest["val_shard"] = {"path": rel, **meta}
            manifest["val_tokens"] = val_tokens
            val_dirty = False
            wrote = True
            print(
                f"[prepare] wrote val.bin: {val_tokens:,} tokens "
                f"(sha256 {manifest['val_shard']['sha256'][:12] if manifest['val_shard'] else '--'}...)"
            )
        new_state = {
            "docs_seen": int(committed_docs_seen),
            "last_doc_id": committed_last_doc_id,
            "train_tokens": manifest["train_tokens"],
            "val_tokens": manifest["val_tokens"],
        }
        changed_state = new_state != manifest["resume_state"]
        if not (wrote or force or changed_state):
            return
        manifest["resume_state"] = new_state
        manifest["status"] = (
            "complete"
            if manifest["train_tokens"] >= target_train
            and manifest["val_tokens"] >= target_val
            else "in_progress"
        )
        manifest["target_train_tokens"] = target_train
        manifest["target_val_tokens"] = target_val
        manifest["shard_tokens"] = int(args.shard_tokens)
        manifest["updated_at"] = _now()
        validate_manifest(manifest)
        atomic_write_json(manifest_path, manifest)

    spec = {
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "text_field": getattr(args, "text_field", "text"),
    }
    iterator = iter_documents(
        spec, docs_seen, documents=documents, text_field=spec["text_field"]
    )
    doc_batch = max(1, int(getattr(args, "doc_batch", 1024)))
    reached = False
    val_hash_rate = float(getattr(args, "val_hash_rate", DEFAULT_VAL_HASH_RATE))
    fixed_val = bool(val_from_entry is not None or manifest.get("val_fixed"))
    for batch in _batched_docs(iterator, getattr(args, "limit_docs", None), doc_batch):
        texts = [record[2] for record in batch]
        encoded_batch = adapter.encode_batch(texts)
        if len(encoded_batch) != len(batch):
            raise RuntimeError("tokenizer encode_batch returned wrong length")
        for (index, doc_id, _text), base_ids in zip(batch, encoded_batch):
            ids = list(base_ids)
            if ids:
                low, high = min(ids), max(ids)
                if low < 0 or high >= vocab_size:
                    raise ValueError(
                        f"tokenizer produced id {high if high >= vocab_size else low} "
                        f"outside vocab_size {vocab_size} for document {doc_id!r}"
                    )
            ids.append(adapter.eos_id)
            is_val_doc = assign_split(doc_id, val_hash_rate) == "val"
            last_doc_id = doc_id
            last_processed_idx = index
            processed_any = True
            if is_val_doc:
                # Doc-hash validation documents never enter train. With
                # val_from the fixed validation shard is reused as-is.
                if not fixed_val and val_tokens < target_val:
                    val_buffer.extend(ids)
                    val_tokens += len(ids)
                    val_dirty = True
            else:
                processed_docs_count += 1
                if train_committed + len(train_buffer) < target_train:
                    train_buffer.extend(ids)
            if len(train_buffer) >= int(args.shard_tokens):
                commit(index + 1, last_doc_id)
            if (
                train_committed + len(train_buffer) >= target_train
                and val_tokens >= target_val
            ):
                reached = True
                break
        if reached:
            break
    if processed_any:
        commit(last_processed_idx + 1, last_doc_id)

    elapsed = time.perf_counter() - started_wall
    new_tokens = (
        int(manifest["train_tokens"]) + int(manifest["val_tokens"])
        - start_train_tokens
        - start_val_tokens
    )
    if processed_docs_count:
        print(
            f"[prepare] processed {processed_docs_count:,} docs this run | "
            f"{new_tokens:,} tokens in {elapsed:.2f}s = "
            f"{new_tokens / max(elapsed, 1e-9):,.1f} tokens/s"
        )
    if manifest["status"] == "complete":
        print(
            f"[prepare] complete: {manifest['train_tokens']:,} train tokens in "
            f"{len(manifest['shards'])} shards, {manifest['val_tokens']:,} val tokens"
        )
    else:
        print(
            f"[prepare] in progress: {manifest['train_tokens']:,} train tokens "
            f"(target {target_train:,}), {manifest['val_tokens']:,} val tokens "
            f"(target {target_val:,}); rerun to resume"
        )
    print(f"[prepare] manifest -> {manifest_path}")
    return manifest


def parse_shard_range(text: str) -> list[int]:
    parts = str(text).replace("-", ":").split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("shard range must be START:END (or START-END)")
    try:
        start, end = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shard range bounds must be integers") from exc
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError("shard range requires 0 <= START < END")
    return [start, end]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument(
        "--dataset-config", "--config", dest="dataset_config", default="sample-10BT"
    )
    parser.add_argument(
        "--text-field",
        default="text",
        help="record field containing document text (default: text)",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--out-dir", default="/content/drive/MyDrive/our_llm/data"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1_300_000_000,
        help="token budget for this chunk/run (default: 1.3B ≈ 2.6 GB fp16)",
    )
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument(
        "--skip-docs",
        type=int,
        default=0,
        help="skip this many documents from the dataset before chunk 0 (chunked prep)",
    )
    parser.add_argument(
        "--val-from",
        default=None,
        help=(
            "reuse the fixed validation shard from an earlier prepared chunk dir "
            "(or manifest.json); val docs in this chunk are excluded from train"
        ),
    )
    parser.add_argument(
        "--shard-range",
        type=parse_shard_range,
        default=None,
        metavar="START:END",
        help="write only global train shards START..END-1 for this chunk",
    )
    parser.add_argument(
        "--tokenizer", choices=["hf", "repo-bpe", "tiktoken"], default="hf"
    )
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--eos-token-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--dtype", choices=["auto", *DTYPE_NAMES], default="auto")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="resume an existing compatible manifest (default: on)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--num-proc", type=int, default=4)
    parser.add_argument("--doc-batch", type=int, default=1024)
    parser.add_argument(
        "--val-hash-rate", type=float, default=DEFAULT_VAL_HASH_RATE
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    manifest = prepare_dataset(args)
    print(
        f"[prepare] dtype={manifest['dtype']} vocab={manifest['vocab_size']} "
        f"eos={manifest['eos_token_id']} status={manifest['status']}"
    )
    return manifest


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        sys.stdout.flush()
        sys.stderr.flush()
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        os._exit(code)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)