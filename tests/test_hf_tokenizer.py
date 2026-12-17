"""Tests for the HF byte-level tokenizer trainer, repo adapter and benchmark."""

import hashlib
import json
import random
import string

import pytest

from src.hf_tokenizer import (
    DEFAULT_EOS_TOKEN_ID,
    DEFAULT_VOCAB_SIZE,
    EOS_TOKEN,
    load_tokenizer,
    save_tokenizer_json,
    sha256_file,
    train_byte_level_bpe,
)
from src.tokenizer import Tokenizer


def _synthetic_text(n_words: int = 60000, seed: int = 0) -> str:
    rnd = random.Random(seed)
    words = [
        "".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(2, 9)))
        for _ in range(300)
    ]
    return " ".join(rnd.choice(words) for _ in range(n_words))


@pytest.fixture(scope="module")
def tiny_tokenizer_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    text = _synthetic_text()
    tok = train_byte_level_bpe([text], vocab_size=512)
    save_tokenizer_json(tok, str(path))
    return str(path)


def test_train_byte_level_bpe_exact_vocab_and_eos():
    tok = train_byte_level_bpe([_synthetic_text(30000)], vocab_size=512)
    assert len(tok.get_vocab()) == 512
    assert tok.get_vocab_size(with_added_tokens=False) == 511
    assert tok.token_to_id(EOS_TOKEN) == 511
    ids = tok.encode("hello wörld — 你好 🚀", add_special_tokens=False).ids
    assert all(0 <= i < 512 for i in ids)
    assert tok.decode(ids) == "hello wörld — 你好 🚀"
    assert DEFAULT_VOCAB_SIZE == 8192
    assert DEFAULT_EOS_TOKEN_ID == 8191


def test_train_byte_level_bpe_too_small_sample_raises():
    with pytest.raises(ValueError, match="vocab"):
        train_byte_level_bpe(["tiny text repeated " * 3], vocab_size=512)


def test_save_tokenizer_json_is_atomic_and_hashes(tiny_tokenizer_path):
    tok = load_tokenizer(tiny_tokenizer_path)
    assert tok.token_to_id(EOS_TOKEN) == 511
    assert len(tok.get_vocab()) == 512
    digest = sha256_file(tiny_tokenizer_path)
    assert digest == hashlib.sha256(
        open(tiny_tokenizer_path, "rb").read()
    ).hexdigest()
    # Re-saving produces the same sha256 and no leftover temp files.
    import os

    out = tiny_tokenizer_path + ".copy.json"
    second = save_tokenizer_json(tok, out)
    assert second == digest
    assert not [p for p in os.listdir(os.path.dirname(out)) if ".tmp" in p]


def test_train_tokenizer_script_text_file_small(tmp_path, tiny_tokenizer_path):
    from scripts.train_tokenizer import main as train_main, parse_args

    args = parse_args([])
    assert args.sample_mb == 300.0
    assert args.vocab_size == 8192
    assert args.dataset == "HuggingFaceFW/fineweb-edu"
    assert args.dataset_config == "sample-10BT"

    sample = tmp_path / "sample.txt"
    sample.write_text(_synthetic_text(12000), encoding="utf-8")
    out = tmp_path / "out" / "tokenizer.json"
    info = train_main(
        [
            "--text-file",
            str(sample),
            "--sample-mb",
            "10",
            "--vocab-size",
            "512",
            "--out",
            str(out),
        ]
    )
    assert out.exists()
    assert info["vocab_size"] == 512
    assert info["eos_token_id"] == 511
    assert info["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert info["docs"] == 1
    assert info["chars"] > 0 and info["bytes"] > 0


def test_repo_fast_encoder_matches_legacy_and_hf(tiny_tokenizer_path):
    from src.bench_tokenizer import repo_tokenizer_from_hf

    hf_tok = load_tokenizer(tiny_tokenizer_path)
    repo_tok, canonical_to_hf = repo_tokenizer_from_hf(hf_tok)
    assert isinstance(repo_tok, Tokenizer)
    assert len(repo_tok.map_replace) == 511 - 256
    assert max(repo_tok.map_replace) == 510

    text = "hello wörld — 你好 🚀 repeated words repeated words"
    legacy = repo_tok.encode(text)
    fast = repo_tok.encode_fast(text)
    assert fast == legacy
    mapped = [canonical_to_hf[i] for i in fast]
    hf_ids = hf_tok.encode(text, add_special_tokens=False).ids
    assert mapped == hf_ids

    batch = repo_tok.encode_batch_fast([text, "another line 123"])
    assert batch == [
        repo_tok.encode_fast(text),
        repo_tok.encode_fast("another line 123"),
    ]


def test_bench_tokenizer_cli_and_json(tmp_path, tiny_tokenizer_path):
    from src.bench_tokenizer import main as bench_main, parse_args

    args = parse_args([])
    assert args.sample_mb == 10.0
    assert args.tokenizer_path is None
    assert args.out == "results/tokenizer_bench.json"

    sample = tmp_path / "sample.txt"
    sample.write_text(_synthetic_text(3000), encoding="utf-8")
    out = tmp_path / "bench.json"
    payload = bench_main(
        [
            "--text-file",
            str(sample),
            "--sample-mb",
            "1",
            "--tokenizer-path",
            tiny_tokenizer_path,
            "--out",
            str(out),
        ]
    )
    assert out.exists()
    data = json.loads(out.read_text())
    assert data["sample"]["bytes"] == len(sample.read_text().encode("utf-8"))
    assert data["sample"]["chars"] == len(sample.read_text())
    assert data["tokenizer"]["vocab_size"] == 512
    assert data["tokenizer"]["eos_token_id"] == 511
    for key in ("hf_encode_batch", "repo_bpe_rank_priority"):
        row = data["results"][key]
        assert row["tokens"] > 0
        assert row["chars"] > 0
        assert row["seconds"] > 0
        assert row["tokens_per_s"] > 0
        assert row["chars_per_s"] > 0
    assert data["checks"]["repo_matches_hf"] is True
    assert payload["results"]["hf_encode_batch"]["tokens"] > 0


def test_repo_encode_fast_matches_existing_encoder_on_trained_tokenizer():
    tok = Tokenizer()
    text = "the cat sat on the mat. the cat sat again!"
    tok.train(text, num_merges=15)
    for probe in (text, "the mat sat.", "", "cat cat cat"):
        assert tok.encode_fast(probe) == tok.encode(probe)