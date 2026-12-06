# Project Memory — our-llm

## What this is
A learn-by-building GPT project ("When your mother makes an LLM in house"):
from-scratch BPE tokenizer, data loader, embeddings in **pure Python**, then
PyTorch attention/GPT modules following *Build a LLM from Scratch* (Raschka).
Corpus: `data/frankenstein.txt` (441 KB). `README.md` is empty; notes live in `todo.txt`
and two big notebooks under `src/`.

## Layout
- `main.py` — entry point: read `data/*.txt` -> tokenize -> sliding-window batches -> embeddings.
  Config constants at top (CONTEXT_WINDOW=4, STRIDE=4, BATCH_SIZE=8, OUTPUT_DIM=256, MERGE_RATIO=10).
  num_merges = len(text) // 10; vocab_size = 256 + len(tokenizer.map_replace).
- `src/tokenizer.py` — `Tokenizer`: BPE, GPT-2 regex pre-tokenizer, `map_replace: {new_id: (l, r)}`,
  `train/encode/decoder/save_vocab/load_vocab` (vocab.json + derived `*_merges.json`).
- `src/data_loader.py` — pure-Python `DatasetPreparation` (input = window, target = shifted by 1)
  + `create_dataloader` generator (shuffle/drop_last).
- `src/embedding.py` — pure-Python `Embedding` lookup, `sinusoidal_positional_encoding`,
  `add_embeddings` (broadcast (B,S,D)+(S,D)), `get_shape`.
- `src/attentions/` — PyTorch, executed at import (module-level demo code):
  `simplified_attention.py`, `self_attention.py` (+`SelfAttention` class),
  `causel_attention.py` (`CausalAttention`, note the filename typo),
  `multi_head_attention.py` (`MultiHeadAttention`, references undefined `batch` at module level -> crashes if imported).
- `src/LLM_arch/llm_class.py` — GPT skeleton: `DummyGPTModel`, `LayerNorm`, `GELU`,
  `FeedForward`, `TransformerBlock`; cfg dict (GPT-2 124M sizes: vocab 50257, ctx 1024, emb 768).
- `src/our_llm/__init__.py` — stub `main()` (declared as console script `our-llm` in pyproject).
- Tests: `tests/` cover tokenizer, data_loader, embedding — **53 passed** via `uv run pytest -q`
  (or `make test`). `tests/conftest.py` makes `src` importable.

## Commands
- Run: `make` (uv sync + `uv run python3 main.py`) or `uv run python main.py`
- Test: `make test`
- Python >= 3.14, managed with uv; deps: numpy, regex, torch, tqdm (+ pytest dev).
- Notebooks contain the full book walkthrough (312 + 443 cells); `src/` modules are the distilled versions.

## Conventions / gotchas
- Tests import as `from src.tokenizer import ...`; `main.py` inserts `src/` into sys.path.
- `tokenizer_vocab.json` / `tokenizer_vocab_merges.json` are the trained cache at repo root;
  delete them to force retraining.
- `.env` holds an API key — never commit it.
- Style: type hints, module docstrings, small pure functions. `todo.txt` tracks next steps
  (GELU derivative, lint-strict, README from notebook notes).
