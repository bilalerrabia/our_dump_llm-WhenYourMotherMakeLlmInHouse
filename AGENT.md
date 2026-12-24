# Project Memory — our-llm

## What this is
A learn-by-building GPT ("When your mother makes an LLM in house"): from-scratch
BPE tokenizer, data loader, embeddings in pure Python, then a PyTorch GPT whose
components are config-switchable (MHA/GQA, learned PE/RoPE, dense FFN/MoE).
Follows *Build a LLM from Scratch* (Raschka) and now diverges toward a modern stack.
Corpus: everything under `data/` (currently `dd.txt`, ~441 KB). `src/corpus.py`
reads `.txt .text .md .markdown .rst .pdf .docx .epub`, walks directories sorted,
joins documents with a blank line, and skips unsupported/unparseable/empty files
with a reason. `PLAN.md` is the modernization roadmap; `results/summary.md` holds run comparisons.

## Modern model stack (canonical: `src/LLM_arch/`)
- `config.py` — `GPTConfig` dataclass. Strict validation: `attn_impl` is explicit
  (`mha` requires n_kv_heads None/equal, `gqa` requires n_kv_heads < n_heads with no
  silent mha rewrite; the CLI requires an explicit `--n-kv-heads` for `--attn gqa`,
  while `GPTConfig` itself still derives `max(1, n_heads // 4)` if None, `mla` requires
  n_kv_heads None and pos_encoding="rope");
  `pos_encoding` in {learned, rope}; `norm_type` in {rmsnorm, layernorm} (default
  rmsnorm); MoE fields (`n_experts`, `top_k`, `aux_loss_coef`, `expert_inner_dim`);
  MLA fields (`kv_lora_rank` -> `emb_dim // 4`, `qk_rope_head_dim` -> half a head,
  even, `mla_kv_norm` default False); `capacity_factor` removed. Default model is
  133.7M-class (133,664,496 with RMSNorm): d=768, 21 layers, 12 heads, 3 KV heads,
  GELU FFN inner 3120, vocab 1256, dropout 0.0; RoPE + GQA. MHA stays available.
- `rope.py` — `RotaryEmbedding` (split-half / Llama convention), precomputed cos/sin
  cache, `position_offset` for future KV-cache decoding.
- `attention.py` — one `Attention` class: `n_kv_heads < n_heads` is GQA (KV expanded
  with `repeat_interleave`), causal mask buffer, RoPE applied to q/k before expansion.
  `cache_values_per_token()` reports 2 KV values per KV head dim.
  MLA is available as `attn_impl="mla"` and is the best tiny-scale row (see Results).
- `mla.py` — `MultiHeadLatentAttention` (phase 5). KV side compressed to one latent
  `c_kv` (`kv_lora_rank` dims) plus a shared decoupled rotary key
  (`qk_rope_head_dim`), both up-projected per head; values keep `d_nope` per head and
  `out_proj` maps `n_heads * d_nope` back to d. Deliberate deviations from
  DeepSeek-V2: full-rank queries (no `W_dq`/`W_uq`); RMSNorm on `c_kv` is optional
  via `--mla-kv-norm` (default off, preserves exact MHA reduction test). Cache is
  `kv_lora_rank + qk_rope_head_dim` per token per layer; MLA has no KV heads
  (`n_kv_heads=None`) and requires `--pos rope`.
- `layers.py` — `RMSNorm` (default, scale only, eps 1e-6), `LayerNorm` (optional
  `--norm layernorm`), `make_norm`, `GELU` (tanh approximation), dense `FeedForward`.
- `presets.py` — cache-matched GQA/MLA pairs (n_kv 1/2/3/6 <-> rank 96/224/352/736,
  rope 32) with `assert_cache_pair` and `assert_same_except_attention`.
- `moe.py` — `Router` (top-k, renormalized), `MoE` (per-expert dispatch + weighted
  combine), `load_balancing_loss` (Switch-style; uniform routing -> 1.0).
- `model.py` — `TransformerBlock` (pre-norm, residuals), `GPTModel`; `last_aux_loss`
  exposes the mean MoE aux loss to the trainer; `param_count`,
  `active_param_count` (top_k/n_experts of experts), `kv_cache_bytes`.
- `llm_class.py` — older book skeleton (`DummyGPTModel` etc.), now import-safe but
  superseded by `model.py`.

## Harness
- `src/hf_tokenizer.py`, `scripts/train_tokenizer.py` — Decision D1 HF byte-level
  BPE trainer: total vocab exactly `--vocab-size` (default 8192) including EOS
  `<|endoftext|>` at id 8191; streams 300 MB FineWeb-Edu sample-10BT by default;
  atomic `tokenizer.json` save + sha256 print. `tokenizers` pinned `>=0.19,<1.0`
  (1.0.0 is a pre-release rework without `trainers`/`ByteLevel`).
- `src/bench_tokenizer.py` — compares HF `encode_batch` vs the repo
  `Tokenizer.encode_batch_fast` (rank-priority BPE with word cache, added to
  `src/tokenizer.py`) on the same sample; `repo_tokenizer_from_hf` converts HF
  merges to repo ids and verifies equality.
- `src/data_format.py`, `src/prepare_data.py` — stream FineWeb-Edu to uint16/32
  shards + atomic `manifest.json`; EOS after every doc; validation docs by
  SHA-1 doc-id hash; resumable after kill; larger `--max-tokens` appends new
  shards and keeps old train shards + val shard byte-identical. `--num-proc` is
  accepted but currently single-process (`--doc-batch` uses batched HF encode).
- `src/sharded_data.py` — `ShardManifest.from_file` (hash/size verification),
  `MMapShards` (memmap `'r'`), `WindowSampler` (PCG64(seed+epoch) permutation),
  `ShardedBatchLoader` (deterministic no-replacement windows, no window crosses
  shard boundary, exact `state_dict`/`load_state_dict`, fixed ordered val
  batches), `copy_shards_local` (streaming copy + sha256 verify), CLI
  `verify`/`copy`.
- CLI scripts using `datasets` use an `os._exit` wrapper after flushing output
  because the installed datasets streaming generator cleanup can hang shutdown.
- `src/LLM_arch/sdpa.py` — SDPA wrapper with manual reference; GQA `enable_gqa`
  (fallback repeat only if unsupported) and MLA pad-V/slice fallback; records
  `last_backend` / model `last_attn_backends`.
- `src/LLM_arch/moe.py` — sorted-by-expert dispatch (one `counts.tolist()` sync
  per layer), `forward_loop_reference` for equivalence tests, per-layer router
  stats (`tokens_per_expert`, `router_entropy`, `max_load`, `aux_loss`).
- Stage 3 harness: `src/checkpoint.py` (atomic save/load, latest pointer,
  rotation keep-last/best), `src/logging_utils.py` (fsynced JSONL logger,
  MetricsState, atomic summary), `src/status.py` (ETA from rolling tokens/s),
  `src/bench_train.py` (step timing + projections), `scripts/t4_smoke.py`,
  `scripts/lr_pilot.py`, `tests/golden/` (fp32 forward regression).
- Stage 4 harness: `src/drive_sync.py` (atomic verified sync copies, weights-only
  best, pruning 2 full + best under 3.7 GiB, restore newer local/sync checkpoint
  with metrics offset + summary; `train.py --sync-dir/--sync-keep-last/--sync-max-gb`;
  interval counters + legacy generator state stored for exact resume),
  `colab/run.ipynb` + `colab/sweep.py` (data-driven run specs, skip complete,
  resume auto, short-budget sweep presets, status/bench/aggregation cells),
  `src/LLM_arch/cache.py` (post-RoPE K/V at n_kv heads or MLA c_kv+k_pe only,
  dtype-configurable, measured nbytes = formula), `Attention`/`MultiHeadLatentAttention`/
  `GPTModel` `cache=`/`use_cache=`/`absorbed=` inference branches separate from the
  frozen training forward, MLA naive+absorbed (`prepare_absorbed_weights`),
  `GPTConfig.rope_max_len` + `RotaryEmbedding.ensure_len` for >context inference,
  `src/bench_infer.py` (prefill/decode tok/s, peak memory, measured cache bytes,
  per-row OOM), `src/compare.py` extended (load_summaries + JSONL, markdown/LaTeX,
  4 vector PDF figures in Okabe-Ito palette), `scripts/stage4_cpu_suite.py` (tiny
  CPU end-to-end sweep -> bench -> compare).
- Stage 6 harness: `src/match_configs.py --out-tex` (booktabs table, vocab
  header comment), `src/prepare_data.py` chunked FineWeb-Edu support
  (`--config/--text-field/--skip-docs/--val-from/--shard-range`, default
  `--max-tokens 1.3B`; manifest records document_offset/text_field/
  tokenizer_hash/val_fixed; doc-hash val excluded from train),
  `ChunkedBatchLoader` + `train.py --data-manifests` (ordered chunks, global
  no-replacement permutation, fixed val shard, exact state restore incl.
  combined manifest_hash/chunk_hashes), tokenizer `--config/--text-field/
  --sample-size-mb/--info-out`, and `scripts/eval_zero_shot.py` (self-contained
  log-likelihood acc/acc_norm for ARC-Easy/HellaSwag/PIQA/SciQ, HF datasets,
  T4 fp16 autocast, JSON per run).
- Stage 7A resume fix: `src/train.py` `_restore_rng` converts torch RNG byte
  states (incl. `map_location=device` CUDA tensors) back to CPU uint8 via
  `_cpu_byte_tensor`, restores CUDA RNG per device with
  `torch.cuda.set_rng_state`, defensively normalizes numpy/python RNG state;
  legacy `generator_state` uses the same CPU ByteTensor conversion. Audit:
  `Optimizer.load_state_dict` casts state tensors to param device/dtype;
  scheduler/GradScaler/loader state dicts hold only primitives. Tests:
  `tests/test_stage7a.py` (hostile dtype/container restore, CUDA-mapped
  checkpoint skipped on CPU, per-device CUDA calls, resumed vs uninterrupted
  identical losses/weights).
- Stage 7B usability: `src/train.py` tqdm postfix adds `tokens=seen/total`,
  `tok/s`, `ETA` and a flushed plain `[train] step ... | loss ... | lr ... |
  tok/s ... | ETA ... | tokens ...` line every `--log-every` (default 25) and
  on the final step; `colab/launch.py` single-run entry point finds the latest
  checkpoint in the Drive sync dir, always runs `python -u -m src.train
  --resume auto` in the foreground, echoes unbuffered output and appends it to
  `<sync-dir>/train.log` (re-running the same command continues); `src.status`
  adds percent done, tokens seen/total and last-checkpoint UTC time; CLI cadence
  defaults `--save-every-min 10`, `--keep-last 2` (sweep/lr_pilot match), each
  checkpoint synced to Drive immediately after save; `colab/run.ipynb` updated
  with idempotent setup cell, optional launch cell and status monitor cell.
  Tests: `tests/test_stage7b.py`.
- Stage 8 harness: `src/storage.py` (backend auto-detect kaggle/colab/local,
  `--state-root` replacing hardcoded Drive paths with `--drive-root` legacy
  alias; Kaggle state `/kaggle/working/state`, work `/kaggle/working/work`,
  `/kaggle/input` manifest discovery preferring `chunk_000`); `src/train.py`
  `--max-wallclock-min` + `PauseController` (`--state-root` auto-sync on Kaggle):
  between steps finish current step, save full checkpoint via `save_run_checkpoint`
  (model/optimizer/scheduler/scaler/RNG/data_state), write `PAUSED` marker in
  run dir + sync dir, summary `status="paused"`, skip final eval/save, exit 0;
  SIGTERM/SIGINT install/restored in `main()` pause the same way; re-run clears
  markers and resumes (`pause_reason`, `paused_step` in summary/metrics);
  `_malloc_trim` every 100 steps; `src/kaggle_state.py` (state snapshot
  selection: one latest full ckpt + best.pt + latest.json + metrics/summary/log,
  flattened for Kaggle API dir-skip, `state_manifest.json` sizes+sha256,
  <19 GB check `19e9` bytes, `apply_kaggle_secrets` env/Secrets/kaggle.json,
  private Dataset `our-llm-state-<slug>`, create-new vs create-version,
  verified pull back into checkpoints layout); `kaggle_tools/push_state.py`,
  `kaggle_tools/pull_state.py`, `kaggle_tools/upload_data.py` (chunk_000 dataset),
  `kaggle_tools/run_pair.py` (two runs parallel, CUDA_VISIBLE_DEVICES=0/1, own run/state
  dirs + logs, same `--max-wallclock-min`, spec or JSON config, error report,
  low-memory env), `kaggle_tools/monitor.py` (last 5 plain `[train]` lines),
  `kaggle_tools/run.ipynb` (idempotent setup/pull/data/run_pair/push/monitor).
  Tests: `tests/test_stage8.py`; docs: `STAGE8B_REPORT.md`.
- `src/train.py` — training CLI: old tiny-corpus path plus Stage 2
  `--data-manifest` sharded loader; accumulation/AMP/GradScaler, scheduler skip
  on overflow, CUDA OOM micro-batch halving, atomic exact-resume checkpoints,
  append-only JSONL + summary, expert stats and SDPA backend logging. CLI
  defaults: ctx512, micro8, global batch 131072, lr3e-4 cosine to 10%,
  warmup auto 2.5%, wd0.1, betas(0.9,0.95), clip1.0, precision fp16 (CPU pass
  `--precision fp32`); `--log-every 25`, `--save-every-min 10`,
  `--keep-last 2`.
- `src/compare.py` — table over `results/*.json`, writes `results/summary.md`.

## Classic pipeline (unchanged)
- `main.py` — read data -> pure-Python tokenizer -> sliding windows -> embeddings.
  `read_data()`/`find_data_files()` now delegate to `src/corpus.py` too.
- `src/tokenizer.py` — BPE, GPT-2 regex pre-tokenizer, save/load vocab+merges.
- `src/data_loader.py`, `src/embedding.py` — pure-Python dataset/embeddings.
- `src/attentions/` — book demos; module-level code now under `__main__`, import-safe.
  `causel_attention.py` keeps the filename typo.

## Commands
- Test: `make test` (`uv run pytest -q`) — 282 tests (281 passed, 1 CUDA-only skipped on CPU).
- Stage 4 inference bench: `python -m src.bench_infer --matching-json
  results/matching.json --presets mha_ref:mha,gqa2_mla224:gqa,gqa2_mla224:mla
  --contexts 512,1024,2048,4096,8192 --batch-sizes 1,8 --mla-decode-mode both
  --dtype fp16 --cache-dtype fp16 --device cuda --out results/infer_bench.json`.
- Stage 4 aggregation: `python -m src.compare --results-dir results/runs
  --infer-json results/infer_bench.json --out-md results/summary.md
  --out-tex results/summary.tex --out-dir results/figures`.
- CPU tiny suite: `python scripts/stage4_cpu_suite.py` (writes results/stage4_cpu).
- Colab single-run launcher: `python colab/launch.py --run-name NAME
  --data-manifest MANIFEST [train flags]` (finds latest Drive-sync checkpoint,
  `--resume auto`, foreground unbuffered, appends `<sync-dir>/train.log`).
- Kaggle state push/pull: `python kaggle_tools/push_state.py --run NAME --state-root
  /kaggle/working/state`; `python kaggle_tools/pull_state.py --run NAME --missing-ok`.
- Kaggle pair runner: `python kaggle_tools/run_pair.py --specs SPEC_A SPEC_B
  --data-manifest MANIFEST --max-wallclock-min 690 --sweep-flags "--precision
  fp16 --device cuda"`.
- Kaggle data upload: `python kaggle_tools/upload_data.py --chunk-dir chunk_000
  --dataset-name our-llm-data-chunk-000`.
- Wall-clock pause: `python -m src.train ... --max-wallclock-min 690
  --state-root /kaggle/working/state` (writes full checkpoint + `PAUSED`,
  exits 0; re-run resumes; SIGTERM/SIGINT pause the same way).
- Storage note: on Kaggle `src.train` without `--sync-dir`/`--state-root`
  auto-syncs to `/kaggle/working/state/runs/<run name>`.
- Colab sweep: `python colab/sweep.py --include-sweep ...` (see colab/run.ipynb);
  supports `--lr/--lr-min-frac/--warmup-steps/--sync-keep-last/--sync-max-gb`
  pass-through, `--sweep-presets/--sweep-seeds`, `--run-order`, and prints per-run
  + total Drive bytes at the end.
- Cleanup completed Drive run: `python scripts/cleanup_run.py --drive-run-dir DIR
  [--dry-run]` (refuses unless `summary.json` status == complete; deletes only
  `step_*.pt`, keeps `best.pt`, summary, metrics, latest.json).
- Train: `make train` or the example above. Compare: `make compare`.
- Tokenizer (D1): `python scripts/train_tokenizer.py --out artifacts/tokenizer.json`
  (HF byte-level BPE, total vocab 8192 incl EOS `<|endoftext|>` at id 8191,
  default 300 MB FineWeb-Edu; pass `--config sample-100BT --text-field text
  --sample-size-mb 300 --info-out FILE` for the Stage 6 hash record).
- Stage 6 eval: `python scripts/eval_zero_shot.py --run-dir RUN --tokenizer-path
  artifacts/tokenizer.json --tasks arc_easy,hellaswag,piqa,sciq --device cuda
  --precision fp16 --batch-size 16 --out results/zero_shot_RUN.json`.
- Stage 6 chunked prep: `python -m src.prepare_data --dataset
  HuggingFaceFW/fineweb-edu --config sample-100BT --text-field text --out-dir
  DIR --skip-docs N --max-tokens 1300000000 --val-from FIRST_CHUNK_DIR
  --shard-range A:B`; train with `--data-manifests a/manifest.json,b/manifest.json`.
- Stage 6 matching latex: `python -m src.match_configs --out-tex
  results/matching.tex`.
- Tokenizer bench: `python -m src.bench_tokenizer --tokenizer-path tokens.json`.
- Prepare data: `python -m src.prepare_data --out-dir ... --tokenizer-path ...`
  (`--max-tokens`, `--val-tokens`, `--shard-tokens`, `--resume` default on,
  `--overwrite`; re-run with larger `--max-tokens` appends shards without
  changing existing shards or val shard).
- Load/verify shards: `python -m src.sharded_data verify|copy --manifest ...`
  (`copy --src ... --dst ...` verifies sha256).
- Sharded training: `python -m src.train --data-manifest ... --precision fp16
  --device cuda --context-length 512 --micro-batch 8 --grad-accum 32
  --total-tokens ... --run-dir ... --resume auto` (CPU pass `--precision fp32`).
- Status/ETA: `python -m src.status --run-dir ... --json`.
- Bench/LR pilot/T4 smoke: `python -m src.bench_train ...`,
  `python scripts/lr_pilot.py --data-manifest ...`,
  `python scripts/t4_smoke.py --data-manifest ...`.
- Matching: `python -m src.match_configs --strict` (default vocab 8192 total
  including EOS; writes `results/matching.{json,md}`; pass `--provisional` for
  any other `--vocab-size`).
- Corpus report: `make corpus` (`uv run python -m src.corpus data`).
- Classic demo: `make` / `uv run python main.py`.
- Supported Python >= 3.10, torch >= 2.4 (`requirements-colab.txt` for Colab, pip
  only, no uv). Local verification used Python 3.14.4, torch 2.16.0+cpu, uv-managed.
  `[tool.uv] package = false` keeps `uv add`/`uv sync` from building a wheel.

## Results so far (tiny 1.1M-param era; 2 seeds, 200 steps, dd.txt, 1000 merges)
- learned PE + MHA: val 6.117, 1.130M params, 512 KB KV cache
- RoPE + MHA: 6.015, 1.113M params
- RoPE + GQA (2 KV heads): 6.011, 1.048M params, 256 KB KV cache
- RoPE + MLA (kv_lora_rank 32, rope slice 16): 5.915, 0.990M params, 96 KB KV cache
- RoPE + MoE (4 experts, top-2): 6.015, 2.696M total / 1.642M active, aux ~1.0
Tiny-scale, single-corpus numbers: treat quality deltas as directional, not final.
A longer default-GQA run (1000 steps) reached val 5.224 (`results/long/`).

MLA is the best row here at both seeds (5.897 / 5.934) with 5.5% fewer parameters
and a 2.67x smaller cache than GQA — but it is also a 32-dim rank bottleneck on a
128-dim model, so the margin is not evidence for larger scales. The GQA seed-123
config was re-run under the current CLI and reproduced 5.9982 / 1,047,808 params /
262,144 B exactly, so runs are deterministic; tok/s is not comparable across
sessions (5.1k-11.8k on the same box while other work ran).

## Conventions / gotchas
- `Tokenizer.encode()` does one full pass per merge (~600 chars/s with the 15k-merge
  cache). The trainer caches ids once in `artifacts/`; never re-encode per run.
- Root `tokenizer_vocab*.json` is an older 14,970-merge cache (~150 KB corpus), stale
  vs current data. Training experiments use their own 1000-merge cache in `artifacts/`.
- `find_data_files()`/`read_data()` in `main.py` delegate to `src/corpus.py`, so the
  demo and the trainer read the same documents (the old `DATA_EXTENSIONS` gotcha is gone).
- Corpus formats: plain text is appended as read (universal newlines only), while
  PDF/DOCX/EPUB text is whitespace-normalized. That split is deliberate: it keeps
  existing `.txt` corpora on their old cache tag (`dd.txt` -> `6f781f9e9e`).
- Scanned PDFs have no text layer; pypdf returns nothing and the file is skipped.
  OCR them (`ocrmypdf`) before ingesting. DOCX table cells land after all paragraphs;
  adding a format is one entry in `corpus.EXTRACTORS` (extraction libs are lazy imports).
- `--expert-inner-dim` defaults to 3120 regardless of `--emb-dim`, so a tiny smoke
  config still builds a huge FFN (d=32, 1 layer -> 225k params). Set it explicitly
  when faking small models. The old 200-step table rows used `FeedForward`'s
  `4*d` default (JSON says `expert_inner_dim: null`), so reproduce them at
  d=128 with `--expert-inner-dim 512`.
- MLA has no KV heads (`n_kv_heads=None`); `compare.py` prints `--` in the kv column
  for it and `kv_cache_bytes()` sums each module's `cache_values_per_token()`.
  Setting `--n-kv-heads` with `--attn mha` or `--attn mla` raises an error.
- RoPE is relative: shifting `position_offset` rotates q and k together, so scores
  (and outputs) are unchanged. Never conclude "RoPE is inert" from that; compare a
  model with the rope table against the same weights without one.
- `artifacts/` and `results/` are gitignored generated output.
- Tests import as `from src.LLM_arch...`; `pyproject.toml` sets `pythonpath = ["."]`
  (`tests/conftest.py` is only a comment).
- `.env` holds an API key — never commit it.
- MoE capacity factor / token dropping is not implemented; the dead `capacity_factor`
  config field was removed. MLA is phase 5 but implemented (`--attn mla`).
- Old Results rows above were produced before RMSNorm/dropout-0/weight-decay defaults;
  do not mix them with new Stage 1 runs.
- CPU timings vary with machine load; compare tok/s only within the same session.
- Default 133.7M training state is ~2.2 GB fp32 (weights + grads + Adam); this
  box has 7.6 GB total RAM, so free memory before a real run.