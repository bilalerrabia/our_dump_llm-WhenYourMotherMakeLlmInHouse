"""Stage 6 tests: matching LaTeX, chunked data adapter/loader, zero-shot eval."""

import hashlib
import json
import os
import random
import string
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_format import read_manifest, sha256_file
from src.match_configs import main as matching_main, render_latex
from src.prepare_data import (
    assign_split,
    encode_document,
    iter_documents,
    parse_args as prep_parse_args,
    prepare_dataset,
    HFTokenizerAdapter,
)
from src.sharded_data import (
    ChunkedBatchLoader,
    ShardManifest,
    main as sharded_cli,
)
from src.hf_tokenizer import save_tokenizer_json, train_byte_level_bpe
from scripts.train_tokenizer import iter_texts, parse_args as tok_parse_args


def _synthetic_text(n_words=60000, seed=0):
    rnd = random.Random(seed)
    words = [
        "".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(2, 9)))
        for _ in range(300)
    ]
    return " ".join(rnd.choice(words) for _ in range(n_words))


@pytest.fixture(scope="module")
def tok_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("s6_tok") / "tokenizer.json"
    tok = train_byte_level_bpe([_synthetic_text()], vocab_size=512)
    save_tokenizer_json(tok, str(path))
    return str(path)


@pytest.fixture(scope="module")
def adapter(tok_path):
    return HFTokenizerAdapter(tok_path, expected_vocab_size=512)


def _prep_args(out_dir, tok_path, **overrides):
    argv = [
        "--dataset", "synthetic",
        "--dataset-config", "chunked_tiny",
        "--text-field", "content",
        "--out-dir", str(out_dir),
        "--tokenizer", "hf",
        "--tokenizer-path", str(tok_path),
        "--vocab-size", "512",
        "--max-tokens", "80",
        "--val-tokens", "30",
        "--shard-tokens", "20",
        "--seed", "123",
        "--doc-batch", "1",
        "--val-hash-rate", "0.3",
    ]
    flags = dict(overrides)
    def set_flag(name, value):
        if name in argv:
            argv[argv.index(name) + 1] = str(value)
        else:
            argv.extend([name, str(value)])
    if "max_tokens" in flags:
        set_flag("--max-tokens", flags.pop("max_tokens"))
    if "val_tokens" in flags:
        set_flag("--val-tokens", flags.pop("val_tokens"))
    if "shard_tokens" in flags:
        set_flag("--shard-tokens", flags.pop("shard_tokens"))
    if "skip_docs" in flags:
        set_flag("--skip-docs", flags.pop("skip_docs"))
    for flag_name, arg_name in (
        ("val_from", "--val-from"),
        ("shard_range", "--shard-range"),
        ("text_field", "--text-field"),
        ("dataset_config", "--dataset-config"),
    ):
        if flag_name in flags:
            set_flag(arg_name, flags.pop(flag_name))
    assert not flags, f"unused overrides {flags}"
    return prep_parse_args(argv)


def _chunk_docs(n=80):
    return [
        {
            "id": f"chunk-doc-{i:04d}",
            "content": (
                f"document {i} hello world chunked test text "
                + " ".join(f"w{i}_{j}" for j in range(4 + (i % 5)))
            ),
        }
        for i in range(n)
    ]


def _make_two_chunks(tmp_path, tok_path, docs=None):
    docs = docs or _chunk_docs()
    c0 = tmp_path / "chunk0"
    c1 = tmp_path / "chunk1"
    args0 = _prep_args(
        c0, tok_path, max_tokens=80, val_tokens=30, shard_tokens=20,
        skip_docs=0, shard_range="0:4",
    )
    m0 = prepare_dataset(args0, documents=docs)
    args1 = _prep_args(
        c1, tok_path, max_tokens=80, val_tokens=0, shard_tokens=20,
        skip_docs=m0["resume_state"]["docs_seen"], val_from=str(c0),
        shard_range="4:8",
    )
    m1 = prepare_dataset(args1, documents=docs)
    return m0, m1, c0, c1


def test_matching_latex_out_tex_and_render(tmp_path):
    payload = {
        "status": "FINAL",
        "provisional": False,
        "vocab_size": 8192,
        "target_params": 133_700_000,
        "max_diff_pct": 0.5,
        "inner_step": 8,
        "inner_min": 64,
        "inner_max": 8192,
        "all_within_tolerance": True,
        "rows": [
            {
                "model_type": "moe", "variant": "gqa", "preset": "gqa2_mla224",
                "n_kv_heads": 2, "kv_lora_rank": None, "qk_rope_head_dim": None,
                "expert_inner_dim": 712, "total_params": 133_700_000,
                "active_params": 80_000_000,
                "cache_elements_per_token_per_layer": 256,
            },
            {
                "model_type": "moe", "variant": "mla", "preset": "gqa2_mla224",
                "n_kv_heads": None, "kv_lora_rank": 224, "qk_rope_head_dim": 32,
                "expert_inner_dim": 712, "total_params": 133_700_000,
                "active_params": 79_000_000,
                "cache_elements_per_token_per_layer": 256,
            },
        ],
    }
    tex = render_latex(payload)
    assert "vocab size used: 8192" in tex
    assert "\\begin{tabular}" in tex and "\\toprule" in tex and "\\bottomrule" in tex
    assert "attention" in tex and "n\\_kv/rank" in tex and "d\\_r" in tex
    assert "inner dim" in tex and "total params" in tex
    assert "active params" in tex and "KV cache elements/token/layer" in tex
    rows = [line for line in tex.splitlines() if line.endswith("\\\\") and "&" in line]
    data_rows = [line for line in rows if not line.startswith(("attention", "\\"))]
    assert len(data_rows) == 2
    for line in data_rows:
        assert len(line.replace("\\\\", "").split("&")) == 7
    assert "224" in tex and "32" in tex and "712" in tex

    out_json = tmp_path / "matching.json"
    out_md = tmp_path / "matching.md"
    out_tex = tmp_path / "matching.tex"
    result = matching_main(
        [
            "--target-params", "4000000",
            "--vocab-size", "8192",
            "--models", "dense",
            "--inner-step", "8",
            "--inner-min", "64",
            "--inner-max", "4096",
            "--emb-dim", "768",
            "--n-heads", "12",
            "--n-layers", "1",
            "--context-length", "32",
            "--out", str(out_json),
            "--out-md", str(out_md),
            "--out-tex", str(out_tex),
        ]
    )
    assert out_tex.is_file()
    text = out_tex.read_text()
    assert "% vocab size used: 8192" in text
    assert "moe" not in text and "dense mha" in text
    assert str(result["vocab_size"]) in text


def test_prepare_data_new_flags_text_field_and_manifest_fields(tmp_path, tok_path):
    args = prep_parse_args(
        [
            "--dataset", "HuggingFaceFW/fineweb-edu",
            "--config", "sample-100BT",
            "--text-field", "content",
            "--skip-docs", "7",
            "--val-from", "/tmp/none",
            "--shard-range", "2:5",
            "--max-tokens", "1300000000",
        ]
    )
    assert args.dataset_config == "sample-100BT"
    assert args.text_field == "content"
    assert args.skip_docs == 7
    assert args.val_from == "/tmp/none"
    assert args.shard_range == [2, 5]
    assert args.max_tokens == 1_300_000_000
    with pytest.raises(SystemExit):
        prep_parse_args(["--shard-range", "5:5"])

    docs = _chunk_docs(10)
    out = tmp_path / "field_run"
    argv = [
        "--dataset", "synthetic", "--config", "sample-100BT",
        "--text-field", "content", "--out-dir", str(out),
        "--tokenizer", "hf", "--tokenizer-path", tok_path,
        "--vocab-size", "512", "--max-tokens", "50", "--val-tokens", "0",
        "--shard-tokens", "20", "--doc-batch", "1", "--val-hash-rate", "0.0",
        "--skip-docs", "2", "--shard-range", "3:5",
    ]
    manifest = prepare_dataset(prep_parse_args(argv), documents=docs)
    assert manifest["dataset"] == "synthetic"
    assert manifest["dataset_config"] == "sample-100BT"
    assert manifest["document_offset"] == 2
    assert manifest["text_field"] == "content"
    assert manifest["shard_range"] == [3, 5]
    assert manifest["tokenizer_hash"] == sha256_file(tok_path)
    assert manifest["val_fixed"] is False
    assert manifest["shards"][0]["path"] == "train_0003.bin"
    # Skipped docs (0,1) never appear: first processed doc is index 2.
    ad = HFTokenizerAdapter(tok_path, expected_vocab_size=512)
    expected = encode_document(docs[2]["content"], ad, 511)
    got = np.fromfile(out / manifest["shards"][0]["path"], dtype="<u2").tolist()
    assert got[: len(expected)] == expected

    # Missing text field gives a clear error.
    bad = prep_parse_args(
        [
            "--dataset", "synthetic", "--text-field", "text",
            "--out-dir", str(tmp_path / "bad"), "--tokenizer", "hf",
            "--tokenizer-path", tok_path, "--vocab-size", "512",
            "--max-tokens", "10", "--val-tokens", "0", "--doc-batch", "1",
            "--val-hash-rate", "0.0",
        ]
    )
    with pytest.raises(ValueError, match="'text' field"):
        prepare_dataset(bad, documents=[{"id": "d0", "content": "hello"}])

    # iter_documents respects --text-field.
    spec = {"dataset": "synthetic", "dataset_config": "x", "split": "train",
            "text_field": "content"}
    yielded = list(iter_documents(spec, 1, documents=docs))
    assert yielded[0][0] == 1 and yielded[0][1] == docs[1]["id"]
    assert yielded[0][2] == docs[1]["content"]


def test_chunked_preparation_fixed_val_offsets_and_manifest_consistency(tmp_path, tok_path, adapter):
    docs = _chunk_docs(80)
    m0, m1, c0, c1 = _make_two_chunks(tmp_path, tok_path, docs)
    # Manifest metadata required for chunks.
    for manifest, offset in ((m0, 0), (m1, m0["resume_state"]["docs_seen"])):
        assert manifest["dataset"] == "synthetic"
        assert manifest["dataset_config"] == "chunked_tiny"
        assert manifest["text_field"] == "content"
        assert manifest["document_offset"] == offset
        assert manifest["tokenizer_hash"] == sha256_file(tok_path)
        assert manifest["shard_range"] is not None
    assert m0["val_fixed"] is False and m1["val_fixed"] is True
    assert m0["val_shard"] is not None and m1["val_shard"] is not None
    assert m0["val_shard"]["tokens"] == m1["val_shard"]["tokens"]
    assert m0["val_shard"]["sha256"] == m1["val_shard"]["sha256"]
    assert (c0 / m0["val_shard"]["path"]).read_bytes() == (
        c1 / m1["val_shard"]["path"]
    ).read_bytes()
    # Chunked shard names stay in their global shard ranges.
    assert [s["path"] for s in m0["shards"]][0] == "train_0000.bin"
    assert all(int(s["path"][6:10]) < 4 for s in m0["shards"])
    assert [s["path"] for s in m1["shards"]][0] == "train_0004.bin"
    assert all(4 <= int(s["path"][6:10]) < 8 for s in m1["shards"])
    # Each chunk stops near its 80-token target (one doc overshoot allowed).
    for manifest in (m0, m1):
        assert manifest["train_tokens"] <= 80 + 200
        assert manifest["status"] == "complete"
    # Combined train tokens equal the expected train docs (val docs excluded),
    # no duplicates and no gaps across the chunk boundary.
    combined = []
    for manifest, chunk_dir in ((m0, c0), (m1, c1)):
        for entry in manifest["shards"]:
            combined.extend(
                np.fromfile(chunk_dir / entry["path"], dtype="<u2").tolist()
            )
    end_offset = m1["resume_state"]["docs_seen"]
    expected = []
    for index, doc in enumerate(docs[:end_offset]):
        if assign_split(doc["id"], 0.3) == "val":
            continue
        expected.extend(encode_document(doc["content"], adapter, 511))
    assert combined == expected
    # Validation shard docs are the doc-hash val docs from chunk 0 only.
    val_expected = []
    for doc in docs[: m0["resume_state"]["docs_seen"]]:
        if assign_split(doc["id"], 0.3) == "val":
            val_expected.extend(encode_document(doc["content"], adapter, 511))
    val_bytes = np.fromfile(c0 / "val.bin", dtype="<u2").tolist()
    assert val_bytes[: len(val_expected)] == val_expected

    # Manifest compatibility checks on resume.
    mismatch = _prep_args(
        c0, tok_path, max_tokens=80, val_tokens=30, shard_tokens=20,
        skip_docs=0, shard_range="0:4", text_field="text",
    )
    with pytest.raises(ValueError, match="manifest mismatch"):
        prepare_dataset(mismatch, documents=docs)
    # Tampered fixed-val source is rejected before reuse.
    (c0 / "val.bin").write_bytes(bytes([0]) * (c0 / "val.bin").stat().st_size)
    args1_again = _prep_args(
        tmp_path / "chunk1_again", tok_path, max_tokens=80, val_tokens=0,
        shard_tokens=20, skip_docs=m0["resume_state"]["docs_seen"],
        val_from=str(c0), shard_range="4:8",
    )
    with pytest.raises(ValueError, match="sha256"):
        prepare_dataset(args1_again, documents=docs)


def test_chunk_resume_matches_uninterrupted(tmp_path, tok_path):
    docs = _chunk_docs(40)
    full_dir = tmp_path / "full"
    killed_dir = tmp_path / "killed"

    args_full = _prep_args(full_dir, tok_path, max_tokens=100, val_tokens=30,
                           shard_tokens=20, skip_docs=0)
    args_killed = _prep_args(killed_dir, tok_path, max_tokens=100, val_tokens=30,
                             shard_tokens=20, skip_docs=0)
    full = prepare_dataset(args_full, documents=docs)

    class KillAfterOneDoc:
        def __iter__(self):
            for index, record in enumerate(docs):
                if index == 1:
                    raise KeyboardInterrupt("simulated disconnect")
                yield record

    with pytest.raises(KeyboardInterrupt):
        prepare_dataset(args_killed, documents=KillAfterOneDoc())
    partial = read_manifest(str(killed_dir / "manifest.json"))
    assert partial["status"] == "in_progress"
    resumed = prepare_dataset(args_killed, documents=docs)
    assert resumed["shards"] == full["shards"]
    assert resumed["val_shard"] == full["val_shard"]
    assert resumed["train_tokens"] == full["train_tokens"]
    assert resumed["val_tokens"] == full["val_tokens"]
    assert resumed["document_offset"] == full["document_offset"]
    assert resumed["resume_state"]["docs_seen"] == full["resume_state"]["docs_seen"]
    for entry in full["shards"]:
        assert (killed_dir / entry["path"]).read_bytes() == (
            full_dir / entry["path"]
        ).read_bytes()


def _expected_chunk_windows(manifest_path, context_length):
    manifest = ShardManifest.from_file(str(manifest_path), verify=False)
    windows = []
    for entry in manifest.data["shards"]:
        arr = np.fromfile(
            os.path.join(manifest.base_dir, entry["path"]), dtype=manifest.np_dtype
        )
        count = (len(arr) - 1) // context_length
        for k in range(count):
            start = k * context_length
            windows.append(
                (
                    tuple(arr[start : start + context_length].tolist()),
                    tuple(arr[start + 1 : start + context_length + 1].tolist()),
                )
            )
    return windows


def test_chunked_loader_order_boundaries_and_exact_restore(tmp_path, tok_path):
    m0, m1, c0, c1 = _make_two_chunks(tmp_path, tok_path)
    paths = [str(c0 / "manifest.json"), str(c1 / "manifest.json")]
    ctx = 4
    loader = ChunkedBatchLoader(paths, context_length=ctx, micro_batch=2,
                                grad_accum=1, seed=123)
    exp0 = _expected_chunk_windows(paths[0], ctx)
    exp1 = _expected_chunk_windows(paths[1], ctx)
    assert loader.total_windows == len(exp0) + len(exp1)
    # Global window indices read chunks in order (chunk 0 first, then chunk 1).
    for gi, (x, y) in enumerate(exp0):
        wx, wy = loader._train_window(gi)
        assert tuple(wx.tolist()) == x and tuple(wy.tolist()) == y
    for offset, (x, y) in enumerate(exp1):
        wx, wy = loader._train_window(len(exp0) + offset)
        assert tuple(wx.tolist()) == x and tuple(wy.tolist()) == y
    # Every shard window stays inside its own shard (no boundary crossing).
    for manifest_path in paths:
        manifest = ShardManifest.from_file(manifest_path, verify=False)
        arrays = [
            np.fromfile(
                os.path.join(manifest.base_dir, entry["path"]),
                dtype=manifest.np_dtype,
            )
            for entry in manifest.data["shards"]
        ]
        for x, y in _expected_chunk_windows(manifest_path, ctx):
            matches = 0
            for arr in arrays:
                for start in range(len(arr) - ctx):
                    if (
                        tuple(arr[start : start + ctx].tolist()) == x
                        and tuple(arr[start + 1 : start + ctx + 1].tolist()) == y
                    ):
                        matches += 1
            assert matches >= 1

    # One epoch covers every window exactly once (no replacement): window indices
    # are a permutation and the yielded inputs match the expected multiset.
    from collections import Counter

    total = loader.total_windows
    drawn_indices = []
    for _ in range((total + loader.windows_per_step - 1) // loader.windows_per_step):
        drawn_indices.extend(loader._draw_train_indices(loader.windows_per_step))
    assert sorted(drawn_indices[:total]) == list(range(total))
    idx_loader = ChunkedBatchLoader(paths, context_length=ctx, micro_batch=2,
                                    grad_accum=1, seed=123)
    seen = []
    for _ in range((total + idx_loader.windows_per_step - 1) // idx_loader.windows_per_step):
        for xb, _yb in idx_loader.next_optimizer_step():
            for row in xb.tolist():
                seen.append(tuple(row))
    expected_x = Counter(x for x, _ in exp0 + exp1)
    assert Counter(seen[:total]) == expected_x

    # Exact state restore including epoch rollover.
    loader_a = ChunkedBatchLoader(paths, context_length=ctx, micro_batch=2,
                                  grad_accum=1, seed=123)
    total_steps = 5
    for _ in range(total_steps):
        loader_a.next_optimizer_step()
    state = loader_a.state_dict()
    assert state["manifest_hash"] == loader_a.manifest_hash
    assert state["chunk_hashes"] == loader_a.chunk_hashes
    assert state["windows_consumed"] == 5 * 2
    loader_b = ChunkedBatchLoader(paths, context_length=ctx, micro_batch=2,
                                  grad_accum=1, seed=123)
    loader_b.load_state_dict(state)
    assert loader_b.state_dict() == state
    for _ in range(4):
        sa = loader_a.next_optimizer_step()
        sb = loader_b.next_optimizer_step()
        for (xa, ya), (xb, yb) in zip(sa, sb):
            assert torch.equal(xa, xb) and torch.equal(ya, yb)
    # Validation batches are identical/fixed from the shared val shard.
    va = [loader_a.next_val_batch() for _ in range(2)]
    vb = [loader_b.next_val_batch() for _ in range(2)]
    for (xa, ya), (xb, yb) in zip(va, vb):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    loader_a.reset_val()
    va2 = loader_a.next_val_batch()
    assert torch.equal(va2[0], va[0][0])

    # State for a different chunk order/content/checkpoint is rejected.
    with pytest.raises(ValueError, match="not contiguous"):
        ChunkedBatchLoader(paths[::-1], context_length=ctx, micro_batch=2,
                           grad_accum=1, seed=123)
    loader_c = ChunkedBatchLoader(paths, context_length=ctx, micro_batch=2,
                                  grad_accum=1, seed=123)
    bad_state = dict(state)
    bad_state["manifest_hash"] = "0" * 64
    with pytest.raises(ValueError, match="manifest hash"):
        loader_c.load_state_dict(bad_state)
    bad_chunks = dict(state)
    bad_chunks["chunk_hashes"] = list(reversed(state["chunk_hashes"]))
    with pytest.raises(ValueError, match="chunk_hashes"):
        loader_c.load_state_dict(bad_chunks)


def test_chunk_manifest_consistency_errors(tmp_path, tok_path):
    m0, m1, c0, c1 = _make_two_chunks(tmp_path, tok_path)
    p0, p1 = str(c0 / "manifest.json"), str(c1 / "manifest.json")
    base0 = ShardManifest.from_file(p0, verify=False)
    base1 = ShardManifest.from_file(p1, verify=False)

    def variant(base, **changes):
        data = json.loads(json.dumps(base.data))
        for key, value in changes.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
        return ShardManifest(base.path, data)

    # Tokenizer hash mismatch.
    bad = variant(base1, tokenizer_hash="f" * 64)
    with pytest.raises(ValueError, match="tokenizer_hash"):
        ChunkedBatchLoader([base0, bad], context_length=4, micro_batch=1,
                           grad_accum=1, seed=1, verify=False)
    # Dataset config mismatch.
    bad = variant(base1, dataset_config="other")
    with pytest.raises(ValueError, match="dataset_config"):
        ChunkedBatchLoader([base0, bad], context_length=4, micro_batch=1,
                           grad_accum=1, seed=1, verify=False)
    # Fixed validation shard mismatch.
    val = dict(base1.data["val_shard"])
    val["sha256"] = "0" * 64
    bad = variant(base1, val_shard=val)
    with pytest.raises(ValueError, match="validation shard differs"):
        ChunkedBatchLoader([base0, bad], context_length=4, micro_batch=1,
                           grad_accum=1, seed=1, verify=False)
    # Non-contiguous document offsets.
    bad = variant(base1, document_offset=2)
    with pytest.raises(ValueError, match="not contiguous"):
        ChunkedBatchLoader([base0, bad], context_length=4, micro_batch=1,
                           grad_accum=1, seed=1, verify=False)
    # Missing validation shard.
    bad = variant(base1, val_shard=None)
    with pytest.raises(ValueError, match="validation shard"):
        ChunkedBatchLoader([base0, bad], context_length=4, micro_batch=1,
                           grad_accum=1, seed=1, verify=False)
    with pytest.raises(ValueError, match="non-empty"):
        ChunkedBatchLoader([], context_length=4, micro_batch=1,
                           grad_accum=1, seed=1, verify=False)


def test_train_cli_accepts_chunk_manifests(tmp_path, tok_path):
    m0, m1, c0, c1 = _make_two_chunks(tmp_path, tok_path)
    from src.train import main as train_main

    out_json = tmp_path / "metrics.json"
    run_dir = tmp_path / "run"
    train_main(
        [
            "--data-manifests", f"{c0 / 'manifest.json'},{c1 / 'manifest.json'}",
            "--attn", "gqa", "--n-kv-heads", "2",
            "--emb-dim", "32", "--n-heads", "4", "--n-layers", "1",
            "--expert-inner-dim", "16", "--context-length", "4",
            "--micro-batch", "2", "--grad-accum", "1",
            "--global-batch-tokens", "0", "--steps", "2",
            "--precision", "fp32", "--device", "cpu",
            "--run-dir", str(run_dir), "--resume", "none",
            "--save-every-min", "0", "--eval-every", "1",
            "--eval-batches", "1", "--log-every", "1",
            "--out", str(out_json),
        ]
    )
    metrics = json.loads(out_json.read_text())
    assert metrics["tokens_seen"] == 2 * 2 * 1 * 4
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "complete"
    expected_loader = ChunkedBatchLoader(
        [str(c0 / "manifest.json"), str(c1 / "manifest.json")],
        context_length=4, micro_batch=2, grad_accum=1, seed=123,
    )
    assert summary["manifest_hash"] == expected_loader.manifest_hash
    assert metrics["config"]["vocab_size"] == 512


def test_tokenizer_new_flags_and_text_field_streaming(monkeypatch, tok_path, tmp_path):
    args = tok_parse_args(
        [
            "--dataset", "HuggingFaceFW/fineweb-edu",
            "--config", "sample-100BT",
            "--text-field", "content",
            "--sample-size-mb", "5",
        ]
    )
    assert args.dataset_config == "sample-100BT"
    assert args.text_field == "content"
    assert args.sample_mb == 5.0
    assert args.vocab_size == 8192

    fake = types.ModuleType("datasets")

    def fake_load_dataset(dataset, name=None, split=None, streaming=True):
        return [
            {"content": "hello from texture field"},
            {"content": "second document"},
            {"content": "third document"},
        ]

    fake.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake)
    stats = {}
    texts = list(
        iter_texts(
            dataset="HuggingFaceFW/fineweb-edu",
            dataset_config="sample-100BT",
            sample_bytes=1000,
            text_field="content",
            stats=stats,
        )
    )
    assert texts == [
        "hello from texture field",
        "second document",
        "third document",
    ]
    assert stats["docs"] == 3

    # --info-out records the tokenizer hash alongside the saved tokenizer.
    from scripts.train_tokenizer import main as tokenizer_main

    text_file = tmp_path / "sample.txt"
    text_file.write_text(_synthetic_text(3000, seed=4))
    tok_out = tmp_path / "toy.json"
    info_out = tmp_path / "toy_info.json"
    info = tokenizer_main(
        [
            "--text-file", str(text_file),
            "--sample-mb", "100",
            "--vocab-size", "512",
            "--out", str(tok_out),
            "--info-out", str(info_out),
        ]
    )
    saved_info = json.loads(info_out.read_text())
    assert saved_info["sha256"] == sha256_file(str(tok_out))
    assert saved_info["sha256"] == info["sha256"]
    assert saved_info["vocab_size"] == 512
    assert saved_info["eos_token_id"] == 511


# --- zero-shot evaluation ---------------------------------------------------
def _tiny_checkpoint(tmp_path, tok_path):
    from src.LLM_arch.config import GPTConfig
    from src.LLM_arch.model import GPTModel

    cfg = GPTConfig(
        vocab_size=512,
        context_length=16,
        emb_dim=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="gqa",
        attn_kernel="sdpa",
        expert_inner_dim=16,
    )
    torch.manual_seed(0)
    model = GPTModel(cfg).eval()
    path = tmp_path / "ckpt.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, path)
    return str(path), cfg, model


def test_zero_shot_normalizers_cover_all_tasks():
    from scripts.eval_zero_shot import normalize_record

    arc = normalize_record(
        "arc_easy",
        {
            "question": "What is 2+2?",
            "choices": {"text": ["3", "4"], "label": ["A", "B"]},
            "answerKey": "B",
        },
    )
    assert arc["label"] == 1 and arc["choices"] == ["3", "4"]
    assert "What is 2+2?" in arc["context"]
    hs = normalize_record(
        "hellaswag",
        {"ctx": "A cat", "endings": ["sat", "ran"], "label": "1"},
    )
    assert hs["label"] == 1 and hs["choices"] == ["sat", "ran"]
    piqa = normalize_record(
        "piqa",
        {"goal": "open a jar", "sol1": "twist lid", "sol2": "hit it", "label": 0},
    )
    assert piqa["label"] == 0 and piqa["choices"] == ["twist lid", "hit it"]
    sciq = normalize_record(
        "sciq",
        {
            "question": "Which is a gas?",
            "correct_answer": "oxygen",
            "distractor1": "iron",
            "distractor2": "water",
            "distractor3": "rock",
        },
    )
    assert sciq["label"] == 0
    assert sciq["choices"] == ["oxygen", "iron", "water", "rock"]
    generic = normalize_record(
        "arc_easy",
        {"context": "ctx", "choices": ["a", "b"], "label": 1},
    )
    assert generic == {"context": "ctx", "choices": ["a", "b"], "label": 1}
    with pytest.raises(ValueError):
        normalize_record("unknown", {})


def test_zero_shot_scoring_batch_matches_single_and_metrics(tmp_path, tok_path):
    from scripts.eval_zero_shot import (
        load_checkpoint, load_tokenizer, score_requests, summarize_scores,
    )

    ckpt, cfg, model = _tiny_checkpoint(tmp_path, tok_path)
    tok = load_tokenizer(tok_path)
    examples = [
        {"context": "Question: hello\nAnswer:", "choices": ["yes", "no"], "label": 0},
        {"context": "A cat", "choices": ["sat", "ran"], "label": 1},
    ]
    batch_scores = score_requests(
        model, tok, examples, batch_size=4, max_length=16,
        device="cpu", precision="fp32",
    )
    single_scores = []
    for example in examples:
        single_scores.append(
            score_requests(model, tok, [example], batch_size=1, max_length=16,
                           device="cpu", precision="fp32")[0]
        )
    for bs, ss in zip(batch_scores, single_scores):
        for a, b in zip(bs, ss):
            assert a["tokens"] == b["tokens"] and a["tokens"] > 0
            assert a["sum_logprob"] == pytest.approx(b["sum_logprob"], abs=1e-4)
            assert a["logprob"] == pytest.approx(
                a["sum_logprob"] / a["tokens"], rel=1e-6
            )
    metrics = summarize_scores(examples, batch_scores)
    assert metrics["n"] == 2
    assert 0.0 <= metrics["acc"] <= 1.0
    assert 0.0 <= metrics["acc_norm"] <= 1.0
    # acc uses sum logprob, acc_norm uses normalized logprob.
    pred_sum = [
        max(range(len(s)), key=lambda i: s[i]["sum_logprob"])
        for s in batch_scores
    ]
    pred_norm = [
        max(range(len(s)), key=lambda i: s[i]["logprob"])
        for s in batch_scores
    ]
    assert metrics["acc"] == pytest.approx(
        sum(p == e["label"] for p, e in zip(pred_sum, examples)) / 2
    )
    assert metrics["acc_norm"] == pytest.approx(
        sum(p == e["label"] for p, e in zip(pred_norm, examples)) / 2
    )


def test_eval_zero_shot_cli_cpu_tiny_and_run_dir(tmp_path, tok_path):
    from scripts.eval_zero_shot import main as eval_main, parse_args, resolve_run_checkpoint

    ckpt, cfg, _ = _tiny_checkpoint(tmp_path, tok_path)
    examples_path = tmp_path / "examples.json"
    examples = [
        {"context": "Question: one\nAnswer:", "choices": ["yes", "no"], "label": 0},
        {"context": "Question: two\nAnswer:", "choices": ["red", "blue"], "label": 1},
        {"context": "Question: three\nAnswer:", "choices": ["cat", "dog"], "label": 0},
    ]
    examples_path.write_text(json.dumps(examples))
    out = tmp_path / "zero_shot.json"
    payload = eval_main(
        [
            "--checkpoint", ckpt,
            "--tokenizer-path", tok_path,
            "--tasks", "arc_easy",
            "--examples-json", str(examples_path),
            "--device", "cpu", "--precision", "fp32",
            "--batch-size", "3", "--max-length", "16",
            "--out", str(out),
        ]
    )
    assert out.is_file()
    data = json.loads(out.read_text())
    assert data["tasks"]["arc_easy"]["n"] == 3
    assert 0.0 <= data["tasks"]["arc_easy"]["acc"] <= 1.0
    assert 0.0 <= data["tasks"]["arc_easy"]["acc_norm"] <= 1.0
    assert data["tokenizer_hash"] == sha256_file(tok_path)
    assert data["config"]["vocab_size"] == 512
    assert data["checkpoint"] == os.path.abspath(ckpt)
    assert payload["tasks"]["arc_easy"]["dataset"] == "allenai/ai2_arc"

    # --run-dir resolves checkpoints/best.pt and derives the output name.
    run_dir = tmp_path / "run_x"
    (run_dir / "checkpoints").mkdir(parents=True)
    import shutil

    shutil.copy2(ckpt, run_dir / "checkpoints" / "best.pt")
    assert resolve_run_checkpoint(str(run_dir)) == str(
        (run_dir / "checkpoints" / "best.pt").resolve()
    )
    args = parse_args(
        [
            "--run-dir", str(run_dir),
            "--tokenizer-path", tok_path,
            "--tasks", "piqa",
            "--examples-json", str(tmp_path / "piqa.json"),
            "--device", "cpu", "--precision", "fp32",
        ]
    )
    assert args.batch_size == 16
    assert args.device == "cpu"
    out2 = tmp_path / "zero_shot_run.json"
    payload2 = eval_main(
        [
            "--run-dir", str(run_dir),
            "--tokenizer-path", tok_path,
            "--tasks", "piqa",
            "--examples-json", str(examples_path),
            "--device", "cpu", "--precision", "fp32",
            "--out", str(out2),
        ]
    )
    assert payload2["tasks"]["piqa"]["n"] == 3
    assert "hello" not in payload2["tasks"]["piqa"]
    with pytest.raises(FileNotFoundError):
        resolve_run_checkpoint(str(tmp_path / "missing_run"))