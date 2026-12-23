"""Synthetic tests for memmapped shards, sampler and exact resume state."""

import os

import numpy as np
import pytest
import torch

from src.data_format import (
    FORMAT_VERSION,
    atomic_write_json,
    compute_manifest_hash,
    write_shard,
)
from src.sharded_data import (
    MMapShards,
    ShardManifest,
    ShardedBatchLoader,
    WindowSampler,
    copy_shards_local,
    main as sharded_cli,
)


def make_dataset(
    tmp_path,
    shard_tokens_list,
    val_tokens_list=None,
    *,
    dtype="uint16",
    vocab_size=512,
    eos_token_id=511,
    seed=123,
    tokenizer_hash="a" * 64,
    status="complete",
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    shards = []
    for index, tokens in enumerate(shard_tokens_list):
        rel = f"train_{index:04d}.bin"
        meta = write_shard(str(tmp_path / rel), tokens, dtype)
        shards.append({"path": rel, **meta})
    val_shard = None
    if val_tokens_list is not None:
        meta = write_shard(str(tmp_path / "val.bin"), val_tokens_list, dtype)
        val_shard = {"path": "val.bin", **meta}
    train_tokens = sum(s["tokens"] for s in shards)
    val_tokens = 0 if val_shard is None else val_shard["tokens"]
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": dtype,
        "vocab_size": vocab_size,
        "eos_token_id": eos_token_id,
        "tokenizer": "hf",
        "tokenizer_hash": tokenizer_hash,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": seed,
        "shard_tokens": 100,
        "target_train_tokens": train_tokens,
        "target_val_tokens": val_tokens,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "shards": shards,
        "val_shard": val_shard,
        "status": status,
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "doc-0",
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        },
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    path = tmp_path / "manifest.json"
    atomic_write_json(str(path), manifest)
    return str(path), manifest


def _expected_windows(shard_tokens_list, context_length):
    windows = []
    for shard_index, tokens in enumerate(shard_tokens_list):
        count = (len(tokens) - 1) // context_length if len(tokens) > context_length else 0
        for k in range(count):
            start = k * context_length
            x = tuple(tokens[start : start + context_length])
            y = tuple(tokens[start + 1 : start + context_length + 1])
            windows.append((shard_index, x, y))
    return windows


def test_mmap_shards_and_window_counts_do_not_span_shard_boundaries(tmp_path):
    shards = [list(range(100, 120)), list(range(200, 213))]  # 20, 13 tokens
    manifest_path, _ = make_dataset(
        tmp_path, shards, val_tokens_list=list(range(300, 325))
    )
    manifest = ShardManifest.from_file(manifest_path)
    assert manifest.dtype_name == "uint16"
    assert manifest.vocab_size == 512 and manifest.eos_token_id == 511
    assert manifest.manifest_hash == compute_manifest_hash(manifest.data)

    mmap = MMapShards(manifest, split="train")
    assert mmap.window_counts(4) == [4, 3]  # floor((20-1)/4), floor((13-1)/4)
    assert mmap.total_tokens == 33
    x, y = mmap.get_window(0, 3, 4)
    assert x.tolist() == [112, 113, 114, 115]
    assert y.tolist() == [113, 114, 115, 116]
    x2, y2 = mmap.get_window(1, 0, 4)
    assert x2.tolist() == [200, 201, 202, 203]
    assert y2.tolist() == [201, 202, 203, 204]

    loader = ShardedBatchLoader(manifest, context_length=4, micro_batch=1, grad_accum=7, seed=123)
    assert loader.total_windows == 7
    step = loader.next_optimizer_step()
    assert len(step) == 7
    drawn = []
    for inputs, targets in step:
        assert inputs.shape == targets.shape == (1, 4)
        assert torch.equal(targets[0, :-1], inputs[0, 1:])
        drawn.append((tuple(inputs[0].tolist()), tuple(targets[0].tolist())))
    expected = [(x, y) for _, x, y in _expected_windows(shards, 4)]
    assert len(set(drawn)) == 7
    assert set(drawn) == set(expected)
    # No window crosses a shard boundary: all x/y values stay in one shard's range.
    for x, y in drawn:
        same_shard = all(100 <= v < 120 for v in x) or all(200 <= v < 213 for v in x)
        assert same_shard


def test_sampler_determinism_epochs_and_no_duplicate_windows():
    a = WindowSampler(50, seed=17, epoch=0)
    b = WindowSampler(50, seed=17, epoch=0)
    assert a.perm.tolist() == b.perm.tolist()
    assert sorted(a.perm.tolist()) == list(range(50))
    assert len(set(a.perm.tolist())) == 50
    c = WindowSampler(50, seed=18, epoch=0)
    assert c.perm.tolist() != a.perm.tolist()
    next_epoch = WindowSampler(50, seed=17, epoch=1)
    assert next_epoch.perm.tolist() != a.perm.tolist()
    assert sorted(next_epoch.perm.tolist()) == list(range(50))


def test_loader_determinism_across_loaders_and_seeds(tmp_path):
    shards = [list(range(100, 100 + 41))]  # 40 windows at context 4
    manifest_path, _ = make_dataset(tmp_path, shards, val_tokens_list=list(range(500, 525)))
    manifest = ShardManifest.from_file(manifest_path)
    loader_a = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=2, seed=7)
    loader_b = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=2, seed=7)
    loader_c = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=2, seed=8)
    for _ in range(3):
        step_a = loader_a.next_optimizer_step()
        step_b = loader_b.next_optimizer_step()
        assert len(step_a) == len(step_b) == 2
        for (xa, ya), (xb, yb) in zip(step_a, step_b):
            assert torch.equal(xa, xb) and torch.equal(ya, yb)
    differs = False
    loader_a2 = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=2, seed=7)
    loader_c2 = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=2, seed=8)
    for _ in range(4):
        sa = loader_a2.next_optimizer_step()
        sc = loader_c2.next_optimizer_step()
        if any(not torch.equal(x, z) for (x, _), (z, _) in zip(sa, sc)):
            differs = True
            break
    assert differs


def test_state_restore_gives_identical_next_k_batches_including_epoch_rollover(tmp_path):
    # 101 tokens at context 4 -> 25 windows; 2 windows/step means a step can
    # straddle the epoch boundary (25 is odd).
    tokens = [(1000 + i) % 500 for i in range(101)]
    manifest_path, _ = make_dataset(
        tmp_path, [tokens], val_tokens_list=list(range(700, 729))
    )
    manifest = ShardManifest.from_file(manifest_path)
    loader_a = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=1, seed=123)
    assert loader_a.total_windows == 25
    for _ in range(13):  # 26 windows consumed: crosses into epoch 1 mid-epoch
        loader_a.next_optimizer_step()
    state = loader_a.state_dict()
    for key in (
        "epoch",
        "cursor_steps",
        "windows_consumed",
        "data_seed",
        "manifest_hash",
        "context_length",
        "micro_batch",
        "grad_accum",
    ):
        assert key in state
    assert state["cursor_steps"] == 13
    assert state["windows_consumed"] == 26
    assert state["data_seed"] == 123
    assert state["manifest_hash"] == manifest.manifest_hash

    loader_b = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=1, seed=123)
    loader_b.load_state_dict(state)
    assert loader_b.state_dict() == state
    for _ in range(6):
        step_a = loader_a.next_optimizer_step()
        step_b = loader_b.next_optimizer_step()
        for (xa, ya), (xb, yb) in zip(step_a, step_b):
            assert torch.equal(xa, xb)
            assert torch.equal(ya, yb)

    # Also restore exactly on an epoch boundary (12 steps = 24 windows).
    loader_c = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=1, seed=123)
    for _ in range(12):
        loader_c.next_optimizer_step()
    boundary_state = loader_c.state_dict()
    loader_d = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=1, seed=123)
    loader_d.load_state_dict(boundary_state)
    for _ in range(5):
        sa = loader_c.next_optimizer_step()
        sb = loader_d.next_optimizer_step()
        for (xa, ya), (xb, yb) in zip(sa, sb):
            assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_state_validation_rejects_mismatched_loader(tmp_path):
    tokens = list(range(1000, 1000 + 41))
    m1, _ = make_dataset(tmp_path / "one", [tokens], val_tokens_list=list(range(500, 525)))
    m2, _ = make_dataset(tmp_path / "two", [tokens], val_tokens_list=list(range(600, 625)))
    l1 = ShardedBatchLoader(m1, context_length=4, micro_batch=2, grad_accum=2, seed=123)
    l1.next_optimizer_step()
    state = l1.state_dict()

    l_other_manifest = ShardedBatchLoader(m2, context_length=4, micro_batch=2, grad_accum=2, seed=123)
    with pytest.raises(ValueError, match="manifest hash"):
        l_other_manifest.load_state_dict(state)
    l_other_seed = ShardedBatchLoader(m1, context_length=4, micro_batch=2, grad_accum=2, seed=999)
    with pytest.raises(ValueError, match="seed"):
        l_other_seed.load_state_dict(state)
    l_other_ctx = ShardedBatchLoader(m1, context_length=8, micro_batch=2, grad_accum=2, seed=123)
    with pytest.raises(ValueError, match="context"):
        l_other_ctx.load_state_dict(state)
    l_other_batch = ShardedBatchLoader(m1, context_length=4, micro_batch=4, grad_accum=1, seed=123)
    with pytest.raises(ValueError, match="micro_batch"):
        l_other_batch.load_state_dict(state)
    bad = dict(state)
    bad["cursor_steps"] = -1
    bad["windows_consumed"] = -1
    with pytest.raises(ValueError):
        l_other_manifest.load_state_dict(bad)


def test_validation_batches_are_fixed_and_identical(tmp_path):
    train = list(range(100, 141))
    val = list(range(700, 725))  # 24 tokens -> 6 windows at context 4
    manifest_path, _ = make_dataset(tmp_path, [train], val_tokens_list=val)
    manifest = ShardManifest.from_file(manifest_path)
    loader_a = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=1, seed=123)
    loader_b = ShardedBatchLoader(manifest, context_length=4, micro_batch=2, grad_accum=1, seed=123)
    assert loader_a.val_total_windows == 6

    seq_a = [loader_a.next_val_batch() for _ in range(3)]
    seq_b = [loader_b.next_val_batch() for _ in range(3)]
    for (xa, ya), (xb, yb) in zip(seq_a, seq_b):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    # Ordered prefix: starts 0 and 4, then 8 and 12.
    assert seq_a[0][0].tolist() == [val[0:4], val[4:8]]
    assert seq_a[0][1].tolist() == [val[1:5], val[5:9]]
    assert seq_a[1][0].tolist() == [val[8:12], val[12:16]]

    loader_a.reset_val()
    seq_a2 = [loader_a.next_val_batch() for _ in range(3)]
    for (xa, ya), (xa2, ya2) in zip(seq_a, seq_a2):
        assert torch.equal(xa, xa2) and torch.equal(ya, ya2)
    # One window on a tiny val shard still yields finite batches.
    tiny_val = [5, 6, 7, 8, 9]
    manifest_tiny, _ = make_dataset(tmp_path / "tiny", [train], val_tokens_list=tiny_val)
    tiny = ShardedBatchLoader(
        ShardManifest.from_file(manifest_tiny),
        context_length=4,
        micro_batch=2,
        grad_accum=1,
        seed=1,
    )
    assert tiny.next_val_batch()[0].shape == (2, 4)


def test_corrupted_shard_detected_and_copy_verifies(tmp_path):
    train = list(range(100, 141))
    val = list(range(700, 725))
    manifest_path, manifest = make_dataset(tmp_path / "src", [train], val_tokens_list=val)
    ShardManifest.from_file(manifest_path)  # valid

    # Missing shard.
    missing_dir = tmp_path / "missing"
    os.makedirs(missing_dir)
    import shutil

    shutil.copy(manifest_path, missing_dir / "manifest.json")
    with pytest.raises(FileNotFoundError, match="missing"):
        ShardManifest.from_file(str(missing_dir / "manifest.json"))

    # Corrupted size and hash on a copy of the source.
    corrupt_dir = tmp_path / "corrupt"
    shutil.copytree(tmp_path / "src", corrupt_dir)
    shard_file = corrupt_dir / manifest["shards"][0]["path"]
    data = bytearray(shard_file.read_bytes())
    data[-1] ^= 0x01
    shard_file.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256"):
        ShardManifest.from_file(str(corrupt_dir / "manifest.json"))

    # copy_shards_local verifies sha256 while copying.
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "local"
    result = copy_shards_local(manifest_path, str(src_dir), str(dst_dir))
    assert set(result["copied"]) == {s["path"] for s in manifest["shards"]} | {"val.bin"}
    for entry in manifest["shards"] + [manifest["val_shard"]]:
        assert (dst_dir / entry["path"]).read_bytes() == (src_dir / entry["path"]).read_bytes()
    local_manifest = ShardManifest.from_file(str(dst_dir / "manifest.json"))
    assert local_manifest.manifest_hash == compute_manifest_hash(manifest)

    # Corrupt source: copy fails, no temp file or partial destination left.
    bad_src = tmp_path / "bad_src"
    shutil.copytree(src_dir, bad_src)
    bad_data = bytearray((bad_src / manifest["shards"][0]["path"]).read_bytes())
    bad_data[0] ^= 0xFF
    (bad_src / manifest["shards"][0]["path"]).write_bytes(bytes(bad_data))
    bad_dst = tmp_path / "bad_dst"
    with pytest.raises(ValueError, match="sha256"):
        copy_shards_local(str(bad_src / "manifest.json"), str(bad_src), str(bad_dst))
    assert not (bad_dst / manifest["shards"][0]["path"]).exists()
    leftovers = [p for p in bad_dst.rglob("*") if ".tmp." in p.name] if bad_dst.exists() else []
    assert leftovers == []


def test_sharded_data_cli_verify_and_copy(tmp_path, capsys):
    manifest_path, manifest = make_dataset(
        tmp_path / "src", [list(range(100, 141))], val_tokens_list=list(range(700, 725))
    )
    loaded = sharded_cli(["verify", "--manifest", manifest_path])
    assert loaded.train_tokens == 41
    out = capsys.readouterr().out
    assert "train" in out.lower() and "val" in out.lower()

    dst = tmp_path / "local"
    sharded_cli(
        ["copy", "--manifest", manifest_path, "--src", str(tmp_path / "src"), "--dst", str(dst)]
    )
    assert (dst / "manifest.json").exists()
    assert (dst / manifest["shards"][0]["path"]).exists()
    assert (dst / "val.bin").exists()
    loaded_local = ShardManifest.from_file(str(dst / "manifest.json"))
    assert loaded_local.manifest_hash == compute_manifest_hash(manifest)