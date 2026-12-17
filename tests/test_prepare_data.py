"""Synthetic tests for src.data_format and src.prepare_data (no network)."""

import hashlib
import json
import os
import random
import string

import numpy as np
import pytest

from src.data_format import (
    compute_manifest_hash,
    dtype_itemsize,
    read_manifest,
    resolve_dtype,
    write_shard,
)
from src.hf_tokenizer import EOS_TOKEN, save_tokenizer_json, train_byte_level_bpe
from src.prepare_data import (
    assign_split,
    encode_document,
    iter_documents,
    parse_args,
    prepare_dataset,
)


def _synthetic_text(n_words=60000, seed=0):
    rnd = random.Random(seed)
    words = [
        "".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(2, 9)))
        for _ in range(300)
    ]
    return " ".join(rnd.choice(words) for _ in range(n_words))


@pytest.fixture(scope="module")
def tiny_tokenizer_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("prep_tok") / "tokenizer.json"
    tok = train_byte_level_bpe([_synthetic_text()], vocab_size=512)
    save_tokenizer_json(tok, str(path))
    return str(path)


@pytest.fixture(scope="module")
def tiny_tokenizer(tiny_tokenizer_path):
    from src.prepare_data import HFTokenizerAdapter

    return HFTokenizerAdapter(tiny_tokenizer_path, expected_vocab_size=512)


def _make_docs(n_docs: int, *, val_ratio: float | None = None, n_val: int = 0):
    """Build deterministic synthetic documents with distinct ids/text."""
    docs = []
    counter = 0
    val_count = 0
    while len(docs) < n_docs:
        doc_id = f"doc-{counter:06d}"
        is_val = assign_split(doc_id) == "val"
        if val_ratio is not None and val_ratio == 0.0 and is_val:
            counter += 1
            continue
        if val_ratio is None and n_val:
            # Choose roughly balanced val/train docs for split tests.
            want_val = len(docs) % 2 == 0 and val_count < n_val
            if is_val != want_val:
                counter += 1
                continue
            if is_val:
                val_count += 1
        text = (
            f"document {counter} hello world this is test text number {counter} "
            + " ".join(f"word{counter}_{j}" for j in range(counter % 7 + 1))
        )
        docs.append({"id": doc_id, "text": text})
        counter += 1
    return docs


def _args(tmp_path, tokenizer_path, **overrides):
    argv = [
        "--dataset",
        "synthetic",
        "--dataset-config",
        "tiny",
        "--split",
        "train",
        "--out-dir",
        str(tmp_path),
        "--tokenizer",
        "hf",
        "--tokenizer-path",
        str(tokenizer_path),
        "--vocab-size",
        "512",
        "--max-tokens",
        "100000",
        "--val-tokens",
        "100000",
        "--shard-tokens",
        "40",
        "--seed",
        "123",
        "--doc-batch",
        "1",
    ]
    flags = dict(overrides)
    if "max_tokens" in flags:
        argv[argv.index("--max-tokens") + 1] = str(flags.pop("max_tokens"))
    if "val_tokens" in flags:
        argv[argv.index("--val-tokens") + 1] = str(flags.pop("val_tokens"))
    if "shard_tokens" in flags:
        argv[argv.index("--shard-tokens") + 1] = str(flags.pop("shard_tokens"))
    if "seed" in flags:
        argv[argv.index("--seed") + 1] = str(flags.pop("seed"))
    if "doc_batch" in flags:
        argv[argv.index("--doc-batch") + 1] = str(flags.pop("doc_batch"))
    if "dtype" in flags:
        argv += ["--dtype", str(flags.pop("dtype"))]
    if "limit_docs" in flags:
        argv += ["--limit-docs", str(flags.pop("limit_docs"))]
    if "val_hash_rate" in flags:
        argv += ["--val-hash-rate", str(flags.pop("val_hash_rate"))]
    if "overwrite" in flags and flags.pop("overwrite"):
        argv.append("--overwrite")
    if "no_resume" in flags and flags.pop("no_resume"):
        argv.append("--no-resume")
    assert not flags, f"unused overrides {flags}"
    return parse_args(argv)


def _train_tokens(manifest, out_dir):
    arrays = []
    for entry in manifest["shards"]:
        arr = np.fromfile(
            os.path.join(out_dir, entry["path"]), dtype=f"<u{dtype_itemsize(manifest['dtype']) * 8 // 8}"
        )
        arrays.append(arr)
    return np.concatenate(arrays) if arrays else np.array([], dtype=np.uint16)


def _val_tokens(manifest, out_dir):
    if manifest["val_shard"] is None:
        return np.array([], dtype=np.uint16)
    return np.fromfile(os.path.join(out_dir, manifest["val_shard"]["path"]), dtype="<u2")


def _expected_ids(docs, adapter, eos_id):
    return [
        encode_document(doc["text"], adapter, eos_id) for doc in docs
    ]


def test_assign_split_is_deterministic_and_reasonable():
    ids = [f"doc-{i}" for i in range(1000)]
    first = [assign_split(i, 0.2) for i in ids]
    second = [assign_split(i, 0.2) for i in ids]
    assert first == second
    assert set(first) == {"train", "val"}
    assert 150 < first.count("val") < 250
    assert assign_split("x", 0.0) == "train"
    assert assign_split("x", 1.0) == "val"


def test_dtype_resolution_and_uint16_bound():
    assert resolve_dtype("auto", 8192) == "uint16"
    assert resolve_dtype("auto", 65535) == "uint16"
    assert resolve_dtype("auto", 65536) == "uint32"
    assert resolve_dtype("uint16", 512) == "uint16"
    assert resolve_dtype("uint32", 512) == "uint32"
    with pytest.raises(ValueError, match="uint16"):
        resolve_dtype("uint16", 65536)
    with pytest.raises(ValueError):
        resolve_dtype("int8", 512)


def test_write_shard_and_manifest_validation(tmp_path):
    path = tmp_path / "s.bin"
    meta = write_shard(str(path), [1, 2, 65535], "uint16")
    assert meta["tokens"] == 3
    assert meta["bytes"] == 6
    assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.fromfile(path, dtype="<u2").tolist() == [1, 2, 65535]
    with pytest.raises(ValueError, match="uint16"):
        write_shard(str(tmp_path / "bad.bin"), [65536], "uint16")

    manifest = {
        "format_version": 1,
        "dtype": "uint16",
        "vocab_size": 512,
        "eos_token_id": 511,
        "tokenizer_hash": "a" * 64,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": 123,
        "shard_tokens": 10,
        "target_train_tokens": 10,
        "target_val_tokens": 0,
        "train_tokens": 3,
        "val_tokens": 0,
        "shards": [{"path": "s.bin", **meta}],
        "val_shard": None,
        "status": "complete",
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "doc-0",
            "train_tokens": 3,
            "val_tokens": 0,
        },
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    loaded = read_manifest(str(manifest_path))
    assert compute_manifest_hash(loaded) == compute_manifest_hash(manifest)
    broken = dict(manifest)
    broken["train_tokens"] = 99
    manifest_path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="train_tokens"):
        read_manifest(str(manifest_path))
    missing = dict(manifest)
    del missing["status"]
    manifest_path.write_text(json.dumps(missing))
    with pytest.raises(ValueError, match="status"):
        read_manifest(str(manifest_path))


def test_eos_appended_once_per_document_and_uint16_shard(
    tmp_path, tiny_tokenizer_path, tiny_tokenizer
):
    docs = [
        {"id": f"train-{i}", "text": f"hello world document {i} " * (i + 1)}
        for i in range(5)
    ]
    args = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=0,
        max_tokens=10**9,
        val_hash_rate=0.0,
        shard_tokens=30,
    )
    manifest = prepare_dataset(args, documents=docs)
    assert manifest["dtype"] == "uint16"
    assert manifest["vocab_size"] == 512
    assert manifest["eos_token_id"] == 511
    assert manifest["val_shard"] is None
    tokens = _train_tokens(manifest, tmp_path)
    expected = []
    for doc in docs:
        ids = encode_document(doc["text"], tiny_tokenizer, 511)
        assert ids[-1] == 511 and ids[:-1] == tiny_tokenizer.encode(doc["text"])
        expected.extend(ids)
    assert tokens.tolist() == expected
    assert int(np.sum(tokens == 511)) == len(docs)
    # No adjacent EOS from a duplicated document boundary.
    assert not np.any((tokens[:-1] == 511) & (tokens[1:] == 511))
    assert manifest["train_tokens"] == len(expected)
    assert manifest["status"] == "in_progress"  # stream ended before huge target


def test_validation_docs_are_disjoint_by_doc_id_hash(
    tmp_path, tiny_tokenizer_path, tiny_tokenizer
):
    docs = _make_docs(40, val_ratio=None, n_val=8)
    assert any(assign_split(d["id"], 0.5) == "val" for d in docs)
    assert any(assign_split(d["id"], 0.5) == "train" for d in docs)
    args = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=10**9,
        max_tokens=10**9,
        val_hash_rate=0.5,
        shard_tokens=30,
    )
    manifest = prepare_dataset(args, documents=docs)
    expected = {doc["id"]: encode_document(doc["text"], tiny_tokenizer, 511) for doc in docs}
    val_docs = [d for d in docs if assign_split(d["id"], 0.5) == "val"]
    train_docs = [d for d in docs if assign_split(d["id"], 0.5) == "train"]
    val_expected = [tok for d in val_docs for tok in expected[d["id"]]]
    train_expected = [tok for d in train_docs for tok in expected[d["id"]]]
    assert _val_tokens(manifest, tmp_path).tolist() == val_expected
    assert _train_tokens(manifest, tmp_path).tolist() == train_expected
    val_ids = {d["id"] for d in val_docs}
    train_ids = {d["id"] for d in train_docs}
    assert val_ids.isdisjoint(train_ids)
    assert manifest["val_tokens"] == len(val_expected)


def test_second_run_is_a_noop(tmp_path, tiny_tokenizer_path):
    docs = [
        {"id": f"doc-{i}", "text": f"hello world document {i} " * (i + 2)}
        for i in range(4)
    ]
    args = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=0,
        max_tokens=50,
        val_hash_rate=0.0,
        shard_tokens=20,
    )
    first = prepare_dataset(args, documents=docs)
    assert first["status"] == "complete"
    manifest_bytes = (tmp_path / "manifest.json").read_bytes()
    shard_hashes = {s["path"]: s["sha256"] for s in first["shards"]}
    second = prepare_dataset(args, documents=docs)
    assert (tmp_path / "manifest.json").read_bytes() == manifest_bytes
    assert second["shards"] == first["shards"]
    assert {s["path"]: s["sha256"] for s in second["shards"]} == shard_hashes


def test_kill_after_first_shard_then_resume_matches_uninterrupted(
    tmp_path, tiny_tokenizer_path
):
    docs = [
        {"id": f"resume-{i}", "text": ("hello world test document " * 12) + f" {i}"}
        for i in range(14)
    ]
    args_kill = _args(
        tmp_path / "killed",
        tiny_tokenizer_path,
        val_tokens=40,
        max_tokens=10**9,
        val_hash_rate=0.3,
        shard_tokens=20,
        doc_batch=1,
    )
    args_full = _args(
        tmp_path / "full",
        tiny_tokenizer_path,
        val_tokens=40,
        max_tokens=10**9,
        val_hash_rate=0.3,
        shard_tokens=20,
        doc_batch=1,
    )

    class KillAfterOneDoc:
        def __init__(self, inner):
            self.inner = inner

        def __iter__(self):
            for index, record in enumerate(self.inner):
                if index == 1:
                    raise KeyboardInterrupt("simulated disconnect")
                yield record

    with pytest.raises(KeyboardInterrupt):
        prepare_dataset(args_kill, documents=KillAfterOneDoc(docs))
    partial = read_manifest(str(tmp_path / "killed" / "manifest.json"))
    assert len(partial["shards"]) == 1
    assert partial["status"] == "in_progress"

    resumed = prepare_dataset(args_kill, documents=docs)
    full = prepare_dataset(args_full, documents=docs)
    assert resumed["status"] == full["status"] == "in_progress"
    assert resumed["shards"] == full["shards"]
    assert resumed["val_shard"] == full["val_shard"]
    assert resumed["train_tokens"] == full["train_tokens"]
    assert resumed["val_tokens"] == full["val_tokens"]
    assert resumed["resume_state"]["docs_seen"] == full["resume_state"]["docs_seen"]
    assert _train_tokens(resumed, tmp_path / "killed").tolist() == _train_tokens(
        full, tmp_path / "full"
    ).tolist()
    assert _val_tokens(resumed, tmp_path / "killed").tolist() == _val_tokens(
        full, tmp_path / "full"
    ).tolist()


def test_larger_max_tokens_appends_without_changing_old_shards_or_val(
    tmp_path, tiny_tokenizer_path
):
    docs = [
        {"id": f"append-{i}", "text": ("hello world append test " * 8) + f" {i}"}
        for i in range(40)
    ]
    args_small = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=30,
        max_tokens=40,
        val_hash_rate=0.3,
        shard_tokens=20,
        doc_batch=1,
    )
    first = prepare_dataset(args_small, documents=docs)
    assert first["status"] == "complete"
    old_shard_bytes = {
        s["path"]: (tmp_path / s["path"]).read_bytes() for s in first["shards"]
    }
    old_shard_entries = list(first["shards"])
    old_val_meta = dict(first["val_shard"])
    old_val_bytes = (tmp_path / old_val_meta["path"]).read_bytes()
    assert old_val_meta["tokens"] > 0

    args_large = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=30,
        max_tokens=200,
        val_hash_rate=0.3,
        shard_tokens=20,
        doc_batch=1,
    )
    second = prepare_dataset(args_large, documents=docs)
    assert second["status"] == "complete"
    assert second["train_tokens"] >= 200
    assert second["train_tokens"] > first["train_tokens"]
    assert len(second["shards"]) > len(first["shards"])
    assert second["shards"][: len(old_shard_entries)] == old_shard_entries
    for rel, data in old_shard_bytes.items():
        assert (tmp_path / rel).read_bytes() == data
    assert second["val_shard"] == old_val_meta
    assert (tmp_path / old_val_meta["path"]).read_bytes() == old_val_bytes


def test_prepare_resume_detects_corrupted_shard_and_manifest_mismatch(
    tmp_path, tiny_tokenizer_path
):
    docs = [
        {"id": f"corrupt-{i}", "text": ("hello world corruption test " * 6) + f" {i}"}
        for i in range(10)
    ]
    args = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=0,
        max_tokens=60,
        val_hash_rate=0.0,
        shard_tokens=20,
        doc_batch=1,
    )
    manifest = prepare_dataset(args, documents=docs)
    assert manifest["shards"]
    shard_path = tmp_path / manifest["shards"][0]["path"]
    data = bytearray(shard_path.read_bytes())
    data[0] ^= 0xFF
    shard_path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256"):
        prepare_dataset(args, documents=docs)

    # Mismatched seed is a clear manifest mismatch.
    args_bad_seed = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=0,
        max_tokens=60,
        val_hash_rate=0.0,
        shard_tokens=20,
        doc_batch=1,
        seed=999,
    )
    with pytest.raises(ValueError, match="manifest mismatch"):
        prepare_dataset(args_bad_seed, documents=docs)


class _FakeWideTokenizer:
    kind = "fake"
    vocab_size = 70000
    eos_id = 69999
    tokenizer_hash = "f" * 64

    def encode(self, text):
        return [0, 69998]

    def encode_batch(self, texts):
        return [self.encode(text) for text in texts]


def test_vocab_over_65535_selects_uint32_and_uint16_raises(tmp_path):
    docs = [{"id": "wide-0", "text": "hello"}]
    args = _args(
        tmp_path / "u32",
        "unused.json",
        val_tokens=0,
        max_tokens=100,
        val_hash_rate=0.0,
        shard_tokens=100,
        doc_batch=1,
    )
    args.vocab_size = 70000
    manifest = prepare_dataset(
        args, documents=docs, tokenizer_adapter=_FakeWideTokenizer()
    )
    assert manifest["dtype"] == "uint32"
    assert manifest["vocab_size"] == 70000
    assert manifest["eos_token_id"] == 69999
    entry = manifest["shards"][0]
    assert entry["bytes"] == entry["tokens"] * 4
    assert entry["tokens"] == 3  # two ids + EOS
    arr = np.fromfile(tmp_path / "u32" / entry["path"], dtype="<u4")
    assert arr.tolist() == [0, 69998, 69999]

    args_bad = _args(
        tmp_path / "u16bad",
        "unused.json",
        val_tokens=0,
        max_tokens=100,
        val_hash_rate=0.0,
        shard_tokens=100,
        doc_batch=1,
        dtype="uint16",
    )
    args_bad.vocab_size = 70000
    with pytest.raises(ValueError, match="uint16"):
        prepare_dataset(args_bad, documents=docs, tokenizer_adapter=_FakeWideTokenizer())


def test_prepared_manifest_loads_with_sharded_loader(
    tmp_path, tiny_tokenizer_path, tiny_tokenizer
):
    from src.sharded_data import ShardManifest, ShardedBatchLoader

    docs = [
        {"id": f"loader-{i}", "text": ("hello world loader integration " * 8) + f" {i}"}
        for i in range(8)
    ]
    args = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=10**9,
        max_tokens=10**9,
        val_hash_rate=0.5,
        shard_tokens=120,
        doc_batch=2,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_dict = prepare_dataset(args, documents=docs)
    manifest = ShardManifest.from_file(str(manifest_path))
    assert manifest.manifest_hash == compute_manifest_hash(manifest_dict)
    loader = ShardedBatchLoader(
        manifest, context_length=8, micro_batch=2, grad_accum=2, seed=123
    )
    assert loader.total_windows > 0 and loader.val_total_windows > 0
    step = loader.next_optimizer_step()
    assert len(step) == 2
    for inputs, targets in step:
        assert inputs.shape == targets.shape == (2, 8)
    x, y = loader.next_val_batch()
    assert x.shape == y.shape == (2, 8)


def test_iter_documents_skip_and_limit(tmp_path, tiny_tokenizer_path):
    docs = [{"id": f"d{i}", "text": f"text {i}"} for i in range(5)]
    spec = {"dataset": "synthetic", "dataset_config": "x", "split": "train"}
    all_docs = list(iter_documents(spec, 0, documents=docs))
    assert [d[0] for d in all_docs] == [0, 1, 2, 3, 4]
    skipped = list(iter_documents(spec, 2, documents=docs))
    assert [d[0] for d in skipped] == [2, 3, 4]
    assert skipped[0][1] == "d2"
    args = _args(
        tmp_path,
        tiny_tokenizer_path,
        val_tokens=0,
        max_tokens=100,
        val_hash_rate=0.0,
        limit_docs=2,
    )
    manifest = prepare_dataset(args, documents=docs)
    assert manifest["resume_state"]["docs_seen"] == 2