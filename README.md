# our-llm

A from-scratch GPT built as a learning project: pure-Python BPE tokenizer, data
loader and embeddings, plus a PyTorch GPT with switchable components — **RoPE**
positional encoding, **grouped-query attention (GQA)**, multi-head **latent
attention (MLA)**, and optional **MoE** feed-forward layers. Training data can
come from plain text, Markdown, PDF, DOCX and EPUB files.

## Setup

Requires Python >= 3.10 and PyTorch >= 2.4. Locally with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

On Google Colab (no uv required), install the extras and use the runtime's preinstalled CUDA torch:

```bash
pip install -r requirements-colab.txt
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
The default model is 133.7M-class (133,664,496 parameters with RMSNorm, d=768,
21 layers, 12 heads, 3 KV heads, GELU FFN width 3120); the exact count depends
on the tokenizer vocabulary (1,256 at 1,000 merges). Pretraining defaults are
`--drop-rate 0.0`, `--norm rmsnorm`, `--weight-decay 0.1` (decay only on Linear
weights; none on biases, embeddings or norms) and `--beta2 0.95`. The fp32
training state is ~2.2 GB; free memory first (7.6 GB total on this box).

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
| `--steps` | `200` when `--total-tokens` unset | optimizer steps (overrides derived steps) |
| `--micro-batch` / `--batch-size` | `8` | micro-batch size |
| `--grad-accum` | `32` | accumulation steps (derived from `--global-batch-tokens` if >0) |
| `--global-batch-tokens` | `131072` | global tokens/step (8*32*512); `0` uses `--grad-accum` |
| `--total-tokens` | `0` (unset) | derive steps = ceil(total / tokens-per-step) |
| `--context-length` | `512` | sequence length |
| `--precision` | `fp16` (requires CUDA; pass `fp32` on CPU) | AMP autocast + GradScaler, fp32 master weights |
| `--attn-kernel` | `sdpa` | `sdpa` (with GQA/MLA fallbacks) or `manual` reference |
| `--moe-dispatch` | `sorted` | sorted-by-expert dispatch or `loop` reference |
| `--expert-stats` / `--no-expert-stats` | on | per-layer router stats in eval JSONL |
| `--data-manifest` | none | use Stage 2 sharded loader instead of tiny corpus |
| `--emb-dim` / `--n-layers` | `768` / `21` | model width / depth |
| `--n-heads` / `--n-kv-heads` | `12` / required for `--attn gqa` | query / KV heads; `--attn gqa` requires an explicit `--n-kv-heads`, and setting it raises an error for MHA/MLA |
| `--norm` | `rmsnorm` | block/final normalization (`rmsnorm` or `layernorm` ablation) |
| `--mla-kv-norm` | off | optional RMSNorm on the MLA compressed latent `c_kv` |
| `--drop-rate` | `0.0` | embedding/attention/residual dropout |
| `--weight-decay` | `0.1` | AdamW decay, applied only to Linear weights |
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
uv run python src/train.py --steps 200 --attn gqa --n-kv-heads 3

# MHA baseline, learned positions
uv run python src/train.py --attn mha --pos learned --out results/mha.json

# MoE: 4 experts, top-2
uv run python src/train.py --n-experts 4 --top-k 2 --out results/moe.json

# MLA: compressed KV latent + decoupled RoPE (--pos rope is required)
uv run python src/train.py --attn mla --out results/mla.json
```

Config validation is strict: `--attn gqa` requires an explicit `--n-kv-heads`
with `n_kv_heads < n_heads` (no implicit GQA-to-MHA conversion and no derived
default), `--n-kv-heads` is rejected for `--attn mha` and `--attn mla`, and
`--attn mla --pos learned` raises an error.
Use `python -m src.match_configs` (default vocab 8192 total including EOS; pass
`--provisional` for other `--vocab-size` values) to search `--expert-inner-dim`
for a 133.7M target; cache-matched pairs live in
`src/LLM_arch/presets.py` (`assert_cache_pair`, `assert_same_except_attention`).

MLA keeps `kv_lora_rank + qk_rope_head_dim` values per token per layer instead
of `2 * n_kv_heads * head_dim`, so its cache is much smaller than GQA's; the
cost is a rank bottleneck on the KV side. At full rank
(`kv_lora_rank == n_heads * d_nope`, no RoPE slice) it is exactly MHA.

## Stage 3 training (AMP, resume, logging, SDPA/MoE dispatch)

Paper defaults on the CLI: context 512, micro-batch 8, global batch 131072
tokens (8 x 32 x 512), AdamW peak LR 3e-4 with linear warmup then cosine to 10%
of peak, betas (0.9, 0.95), weight decay 0.1 on Linear weights only, grad clip
1.0, fp16 autocast + GradScaler with fp32 master weights (CPU needs
`--precision fp32`). Default model forward uses `F.scaled_dot_product_attention`
(GQA via `enable_gqa`, no repeat materialization; MLA pad-V fallback if a
backend rejects E_qk != E_v); `--attn-kernel manual` keeps the reference path.
MoE defaults to sorted-by-expert dispatch with one host sync per layer and
per-layer router stats (`tokens_per_expert`, `router_entropy`, `max_load`,
`aux_loss`) logged at eval. On CUDA OOM the micro-batch is halved and grad-accum
raised to keep tokens/step constant, with the event logged.

```bash
# sharded-loader training with exact-resume checkpoints + JSONL/summary logs
python -m src.train --data-manifest /content/data/manifest.json \
  --attn gqa --n-kv-heads 2 --n-experts 4 --top-k 2 --expert-inner-dim 712 \
  --context-length 512 --micro-batch 8 --grad-accum 32 \
  --total-tokens 1300000000 --precision fp16 --device cuda \
  --run-dir /content/drive/MyDrive/our_llm/runs/gqa_moe_s123 \
  --resume auto --save-every-min 20

# single-run Colab launcher: resumes from Drive, foreground, logs to Drive
python colab/launch.py --run-name gqa_moe_s123 \
  --data-manifest /content/data/manifest.json --attn gqa --n-kv-heads 2 \
  --n-experts 4 --top-k 2 --expert-inner-dim 712 --context-length 512 \
  --micro-batch 8 --grad-accum 32 --total-tokens 1300000000 \
  --precision fp16 --device cuda

# status/ETA from JSONL + checkpoint; time-budget benchmark; LR pilot
python -m src.status --run-dir /content/drive/MyDrive/our_llm/runs/gqa_moe_s123
python -m src.bench_train --data-manifest /content/data/manifest.json \
  --device cuda --precision fp16 --out /content/drive/MyDrive/our_llm/time_budget.json
python scripts/lr_pilot.py --data-manifest /content/data/manifest.json \
  --out-dir /content/drive/MyDrive/our_llm/lr_pilot --device cuda --precision fp16
```

Checkpoints (`src/checkpoint.py`) store model, optimizer, scheduler, scaler,
all RNG states, step, tokens_seen, data-loader state, config, hashes and
versions; writes are temp+fsync+rename; `--save-every-min`, `--keep-last`,
`--keep-best` rotate step files plus `best.pt`. `src/logging_utils.py` writes
append-only fsynced `metrics.jsonl` records (eval `tokens_per_s` excludes eval
time) and an atomic `summary.json`. Golden fp32 forward logits for dense/MoE
MHA/GQA/MLA live in `tests/golden/` (`scripts/make_golden.py` regenerates).
`scripts/t4_smoke.py` runs 30 fp16 steps for GQA-MoE and MLA-MoE at the real
config with one resume cycle; CPU-only tests cover the same code paths.

## Data preparation (Stage 2, FineWeb-Edu)

Tokenizers stay on 0.x (`tokenizers>=0.19,<1.0`): the 1.x pre-release rework has
no `trainers`/`ByteLevel`. Decision D1 uses HF `tokenizers` byte-level BPE with
total vocab **8192 including one EOS special token** `<|endoftext|>` at id
**8191** (8191 BPE ids + EOS). Dataset names were verified with the `datasets`
library: `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, split `train`.

```bash
# 1. Stream 300 MB of FineWeb-Edu, train the tokenizer, print sha256
python scripts/train_tokenizer.py --out artifacts/tokenizer.json

# 2. Benchmark HF encode_batch vs the repo rank-priority encoder on 10 MB
python -m src.bench_tokenizer --tokenizer-path artifacts/tokenizer.json \
  --sample-mb 10 --out results/tokenizer_bench.json

# 3. Prepare 1.3B uint16 train tokens + 10M validation tokens (resumable)
python -m src.prepare_data --tokenizer-path artifacts/tokenizer.json \
  --out-dir data_prepared --max-tokens 1300000000 --val-tokens 10000000

# Re-run with a larger --max-tokens to append new train shards while keeping
# existing train shards and the validation shard byte-identical:
python -m src.prepare_data --tokenizer-path artifacts/tokenizer.json \
  --out-dir data_prepared --max-tokens 2600000000 --val-tokens 10000000

# Verify hashes, or copy shards to local disk with sha256 verification:
python -m src.sharded_data verify --manifest data_prepared/manifest.json
python -m src.sharded_data copy --manifest data_prepared/manifest.json \
  --src data_prepared --dst /content/data
```

`src/data_format.py` holds the manifest schema/hash helpers; `prepare_data`
appends EOS after every document, splits validation documents deterministically
by SHA-1 doc-id hash (disjoint from train), writes little-endian uint16 (or
uint32) shards atomically, and keeps `manifest.json` with shard sha256s and
resume state. `src/sharded_data.py` exposes `ShardManifest`,
`MMapShards`, `WindowSampler`, `ShardedBatchLoader` (deterministic
no-replacement windows, exact `state_dict`/`load_state_dict`, fixed validation
batches) and `copy_shards_local`. Colab CPU cells are in
`colab/prepare_data_cells.md`.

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
- `src/LLM_arch/` — GPT model, RoPE, GQA/MLA attention, MoE, config, cache presets
- `src/match_configs.py` — meta-device parameter matching for dense/MoE variants
- `src` modules: tokenizer/data prep (`scripts/train_tokenizer.py`, `src/hf_tokenizer.py`,
  `src/bench_tokenizer.py`, `src/data_format.py`, `src/prepare_data.py`,
  `src/sharded_data.py`); Stage 3 training (`src/checkpoint.py`,
  `src/logging_utils.py`, `src/status.py`, `src/bench_train.py`,
  `src/LLM_arch/sdpa.py`, `scripts/t4_smoke.py`, `scripts/lr_pilot.py`)
- `colab/prepare_data_cells.md` — CPU-only Colab cells for tokenizer + data prep
- `src/train.py`, `src/compare.py` — training and comparison harness
- `requirements-colab.txt` — extra Colab dependencies (pip, no uv; uses Colab torch)
- `PLAN.md` — roadmap; `AGENT.md` — project memory; `results/summary.md` — comparisons

Generated `artifacts/` (tokenizer/ids caches) and `results/` are gitignored.