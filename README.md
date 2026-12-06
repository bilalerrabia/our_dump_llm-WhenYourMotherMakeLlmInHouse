# our-llm

A from-scratch GPT built as a learning project: pure-Python BPE tokenizer, data
loader and embeddings, plus a PyTorch GPT with switchable components — **RoPE**
positional encoding, **grouped-query attention (GQA)**, multi-head **latent
attention (MLA)**, and optional **MoE** feed-forward layers. Training data can
come from plain text, Markdown, PDF, DOCX and EPUB files.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python >= 3.14.

```bash
uv sync
```

## Test

```bash
make test          # uv run pytest -q
```

## Corpus

`--data` (default `data`) accepts one document or a directory. Supported
formats: `.txt`, `.text`, `.md`, `.markdown`, `.rst`, `.pdf`, `.docx`, `.epub`.
Directories are walked sorted, documents are joined with a blank line, and
files with other suffixes (or with nothing extractable) are skipped with a
printed reason. Plain text is appended as-is; PDF/DOCX/EPUB text is
whitespace-normalized. The tokenizer/ids cache is keyed by the hash of the
joined text, so adding or replacing documents re-tokenizes automatically.

```bash
uv run python -m src.corpus data   # per-file character report
make corpus                        # same
```

Scanned PDFs carry no text layer — OCR them first (e.g. `ocrmypdf`) and ingest
that output. To support another format, add one suffix to `EXTRACTORS` in
`src/corpus.py`.

## Training

All training goes through `src/train.py`. On the first run it trains a BPE
tokenizer on every file under `data/` (currently `dd.txt`, 1000 merges by
default), caches the vocabulary and encoded token ids under `artifacts/`, then
trains the model. Later runs reuse the cache. Shortcut: `make train` (default
settings). Training shows a tqdm progress bar with live loss/aux/lr values.
The default model is 133.7M parameters (d=768, 21 layers, 12 heads, 3 KV heads,
GELU FFN width 3120); the exact count depends on the tokenizer vocabulary
(1,256 at 1,000 merges). The fp32 training state is ~2.2 GB; free memory first
(7.6 GB total on this box).

### Train the tokenizer only

```bash
uv run python src/train.py --tokenizer-only
```

Prints token count, vocabulary size and cache paths, then exits. The first run
trains and caches; later runs load the cache.

### Train the LLM only

```bash
uv run python src/train.py --steps 200
```

Reuses cached tokenizer/ids when present. If the cache is missing, it trains
the tokenizer first (both steps, harmless).

### Train both / force a fresh tokenizer

```bash
uv run python src/train.py --retokenize --merges 1000 --steps 200
```

`--retokenize` ignores cached vocab/ids and rebuilds them. Without it, the
first run does both and later runs reuse the cache. Changing `--merges`,
`--data` or `--max-chars` also changes the cache key.

### Useful options

| Option | Default | Meaning |
|---|---|---|
| `--data` | `data` | corpus file or directory (txt/md/rst/pdf/docx/epub) |
| `--merges` | `1000` | BPE merges (vocab = 256 + merges) |
| `--steps` | `200` | optimizer steps |
| `--batch-size` | `8` | batch size |
| `--context-length` | `128` | sequence length |
| `--emb-dim` / `--n-layers` | `768` / `21` | model width / depth |
| `--n-heads` / `--n-kv-heads` | `12` / `3` | query / KV heads (GQA; ignored by MLA) |
| `--kv-lora-rank` | `emb_dim // 4` | MLA KV latent width |
| `--qk-rope-head-dim` | half a head (even) | MLA decoupled RoPE slice |
| `--expert-inner-dim` | `3120` | FFN inner width (dense and experts) |
| `--pos` / `--attn` | `rope` / `gqa` | positional encoding / attention (`mha`, `gqa`, `mla`) |
| `--n-experts` / `--top-k` | `1` / `1` | MoE experts (e.g. `4` / `2`) |
| `--seed` | `123` | RNG seed |
| `--out` / `--ckpt` | auto / none | metrics JSON / checkpoint path |

Examples:

```bash
# default: RoPE + GQA
uv run python src/train.py --steps 200

# MHA baseline, learned positions
uv run python src/train.py --attn mha --n-kv-heads 4 --pos learned --out results/mha.json

# MoE: 4 experts, top-2
uv run python src/train.py --n-experts 4 --top-k 2 --out results/moe.json

# MLA: compressed KV latent + decoupled RoPE
uv run python src/train.py --attn mla --out results/mla.json
```

MLA keeps `kv_lora_rank + qk_rope_head_dim` values per token per layer instead
of `2 * n_kv_heads * head_dim`, so its cache is much smaller than GQA's; the
cost is a rank bottleneck on the KV side. At full rank
(`kv_lora_rank == n_heads * d_nope`, no RoPE slice) it is exactly MHA.

## Compare runs

```bash
make compare                             # 200-step runs
uv run python src/compare.py --steps 0   # all step budgets
```

Writes `results/summary.md`.

## Classic pure-Python demo

```bash
make    # uv sync + main.py: tokenize -> sliding windows -> embeddings
```

## Layout

- `src/tokenizer.py`, `src/data_loader.py`, `src/embedding.py` — pure Python
- `src/corpus.py` — document ingestion (txt/md/rst/pdf/docx/epub -> text)
- `src/LLM_arch/` — GPT model, RoPE, GQA attention, MoE, config
- `src/train.py`, `src/compare.py` — training and comparison harness
- `PLAN.md` — roadmap; `AGENT.md` — project memory; `results/summary.md` — comparisons

Generated `artifacts/` (tokenizer/ids caches) and `results/` are gitignored.