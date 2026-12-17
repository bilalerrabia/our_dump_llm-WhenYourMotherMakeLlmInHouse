"""HF ``tokenizers`` byte-level BPE helpers (Decision D1).

Total vocabulary is ``vocab_size`` *including* one EOS special token.  The BPE
model itself is trained to ``vocab_size - 1`` tokens (256 byte-level alphabet
symbols plus merges), then the EOS token is appended at id ``vocab_size - 1``
(8191 for the default 8192-token vocabulary).
"""

from __future__ import annotations

import hashlib
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOS_TOKEN = "<|endoftext|>"
DEFAULT_VOCAB_SIZE = 8192
DEFAULT_EOS_TOKEN_ID = DEFAULT_VOCAB_SIZE - 1


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_byte_level_bpe(
    texts,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    eos_token: str = EOS_TOKEN,
    min_frequency: int = 2,
    show_progress: bool = False,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer with exact total ``vocab_size``."""
    if vocab_size < 258:
        raise ValueError(
            "vocab_size must be >= 258 (256 byte alphabet + at least one merge + EOS)"
        )
    bpe_vocab_size = vocab_size - 1
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=bpe_vocab_size,
        min_frequency=min_frequency,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    model_vocab = tokenizer.get_vocab_size(with_added_tokens=False)
    if model_vocab != bpe_vocab_size:
        raise ValueError(
            f"tokenizer reached only {model_vocab} BPE tokens (wanted "
            f"{bpe_vocab_size}); the training sample is too small or not diverse "
            "enough for this vocab_size"
        )
    added = tokenizer.add_special_tokens([eos_token])
    if added != 1:
        raise RuntimeError(f"failed to add EOS token {eos_token!r}")
    eos_id = tokenizer.token_to_id(eos_token)
    total = len(tokenizer.get_vocab())
    if total != vocab_size or eos_id != vocab_size - 1:
        raise RuntimeError(
            f"expected vocab_size={vocab_size} with EOS at {vocab_size - 1}; "
            f"got total={total} eos_id={eos_id}"
        )
    return tokenizer


def save_tokenizer_json(tokenizer: Tokenizer, path: str) -> str:
    """Atomically write tokenizer.json to ``path`` and return its sha256."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        tokenizer.save(tmp)
        with open(tmp, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return sha256_file(path)


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def tokenizer_info(tokenizer: Tokenizer, *, eos_token: str = EOS_TOKEN) -> dict:
    """Return vocab/eos metadata for a loaded tokenizer."""
    vocab = tokenizer.get_vocab()
    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"tokenizer has no special token {eos_token!r}")
    return {
        "vocab_size": len(vocab),
        "bpe_vocab_size": tokenizer.get_vocab_size(with_added_tokens=False),
        "eos_token": eos_token,
        "eos_token_id": eos_id,
    }