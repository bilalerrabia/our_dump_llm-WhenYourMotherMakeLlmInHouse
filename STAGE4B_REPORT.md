# Stage 4B report — inference cache, MLA modes, benchmark, aggregation, CPU suite

Branch `stage4` (from `stage3`). Scope: todo part C (items 5-8: real KV cache,
MLA naive/absorbed, cache/absorption tests, `src/bench_infer.py`), part D
(aggregation and plots), part E (run the whole suite on CPU; T4 commands).
Stage 4A (Drive sync + Colab launcher) is committed separately in
`STAGE4A_REPORT.md`. The training forward is unchanged: `tests/golden/` still
passes without regeneration.

## 1. Test results

Environment: `/tmp/s4venv`, Python 3.13.14, torch 2.16.0+cpu (CPU only, no GPU),
NumPy 2.5.5, matplotlib, tokenizers 0.23.3, pytest.

Full suite after Stage 4:

```
python -m pytest -q
234 passed in 81.16s (0:01:21)
```

Stage 3 baseline was 202 passed. Stage 4 adds 32 tests:
`tests/test_cache.py` (13), `tests/test_bench_infer.py` (5),
`tests/test_compare_stage4.py` (3), `tests/test_stage4_sync.py` (6),
`tests/test_stage4_colab.py` (5).

What Stage 4B tests cover (CPU fp32 unless noted):
- **Cached decode == full forward** (`atol=1e-5, rtol=1e-4`) for MHA, GQA
  (n_kv=2), MLA naive and MLA absorbed; batch 1 and 2; prompt 4-6 + 3-4 decode
  tokens; single-token and multi-token chunks with non-zero `position_offset`;
  dense and MoE (`n_experts=2, top_k=1`).
- **Absorbed == naive** MLA prefill and multi-step decode (dense and MoE), and
  absorbed non-cached full forward == training forward; `prepare_absorbed_weights`
  returns only views/existing-parameter references (no new params; state_dict keys
  and parameter count unchanged).
- **Cache layout/bytes**: MHA/GQA store post-RoPE K/V at `n_kv` heads (GQA axis
  is 2, not n_heads); MLA stores only `c_kv` and shared `k_pe` (no k/v tensors);
  measured `KVCache.nbytes()` equals the formula
  `sum(cache_values_per_token) * tokens * dtype_bytes * batch` exactly for fp32
  and fp16 caches; `reset()` returns nbytes to 0; fp16 cache decode matches full
  forward within 5e-2 (tolerance not asserted exact).
- **Causality and RoPE**: cached prefill/chunked prefill blocks future tokens;
  `rope_max_len` + `RoPE.ensure_len(n)` extend inference beyond the training
  `context_length` while non-cached overflow still raises.
- **bench_infer**: `bench_one` schema and measured cache bytes == formula for
  fp32/fp16 caches, prefill/decode tok/s and peak-memory fields; CLI CPU tiny run
  with MLA naive+absorbed rows; `--presets`/matching.json inner-dim resolution;
  per-row OOM catch (simulated `RuntimeError("... out of memory")`) records
  `oom: true` and continues the remaining rows.
- **Aggregation**: `load_summaries` reads run dirs (summary + JSONL) and legacy
  flat JSON; markdown table, LaTeX booktabs table (escaped names), 4 PDF figures
  with `%PDF` header; `--out-pdf` path; placeholder PDFs when data is missing.
- **CPU end-to-end suite** (`scripts/stage4_cpu_suite.py`, tiny synthetic
  manifest, 2 seeds): `colab/sweep.py` runs all 3 main variants for both seeds
  (`6/6 complete`), sync dirs contain summary/metrics/checkpoints, `bench_infer`
  produced 32 CPU rows (`oom=0`) for contexts 8/16/32/64 x batch 1/2 x
  {MHA, GQA, MLA naive, MLA absorbed}, compare wrote `results/stage4_cpu/results/`
  `summary.md`, `summary.tex`, and 4 PDFs (17-22 KB each, valid headers).
  Tiny 8-step numbers are smoke results only, not quality evidence.

## 2. Implementation summary

### C. Real KV cache and inference (`src/LLM_arch/cache.py`, model/attention/mla)
- `LayerCache` / `KVCache(cfg, batch_size, max_seq_len, dtype, device)` with
  `layer(i)`, `nbytes()` (measured tensor storage), `reset()`. MHA/GQA store
  post-RoPE K/V `(B, n_kv, T, head_dim)`; MLA stores post-norm `c_kv`
  `(B, T, r)` and post-RoPE shared `k_pe` `(B, T, rope_dim)`. Cache tensors are
  allocated in cache dtype (fp32/fp16) and cast to compute dtype on read; storage
  grows exactly with cached tokens so nbytes equals the formula.
- `Attention.forward(x, position_offset=0, cache=None, use_cache=False,
  absorbed=False)`: separate cached branch appends new K/V, builds offset-aware
  causal masks (`causal_mask_for`, SDPA `attn_mask` support added to
  `sdpa.py` with manual reference parity), uses GQA `enable_gqa` with n_kv heads
  over the full cache (no persistent repeated K/V). Non-cache path is the frozen
  training forward (goldens unchanged).
- `MultiHeadLatentAttention.forward(..., cache=None, use_cache=False,
  absorbed=False)`: separate cached naive branch re-expands `k_nope`/`v` from
  full cached `c_kv` each step; absorbed branch (`prepare_absorbed_weights`,
  `_absorbed_attention`, `_cached_absorbed_attention`) absorbs `W_uk` into the
  query and `W_uv`+`out_proj` into a direct latent-to-output map (scaling stays
  `1/sqrt(head_dim)`), works prefill and decode with only the latent+rope cache.
- `GPTModel.forward(in_idx, position_offset=0, cache=None, use_cache=False,
  absorbed=False)`: allocates a default f32 `KVCache` when `use_cache=True` with
  no cache supplied, passes per-layer `LayerCache` to blocks. `GPTConfig` gains
  `rope_max_len: int | None = None` (default keeps context_length; model builds a
  longer RoPE table and allows inference up to it; learned PE still limited to
  context_length). `RotaryEmbedding.ensure_len(n)` extends cos/sin tables.
- `src/bench_infer.py` CLI: `--preset/--variant` or `--presets p:v,...`,
  `--matching-json`, `--checkpoint`, `--contexts`, `--batch-sizes`,
  `--decode-tokens`, `--dtype`, `--cache-dtype`, `--rope-max-len` / `--max-seq-len`,
  `--mla-decode-mode {naive,absorbed,both}`, `--warmup`, `--device`, `--seed`,
  `--out`, plus model dimension overrides for CPU smoke runs. Random tokens only;
  rows include prefill/decode seconds and tokens/s, peak allocated/reserved
  memory, measured `cache_bytes` at context, `cache_bytes_total` after decode,
  formula bytes, elements/token/layer, dtype/cache dtype, GPU/torch versions,
  per-row `oom`/`error`; JSON written atomically.

### D. Aggregation and plots (`src/compare.py`)
- `load_summaries(results_dir, steps_filter=0)` reads `<run>/summary.json` +
  `metrics.jsonl` eval curves and legacy flat `results/*.json` (old
  `load_rows`/`format_table` kept). Summary entries include config, variant,
  model type, seed (also added `seed` to training `summary.json`), params/active,
  cache elements/token/layer (summary value or derived formula), final val loss,
  tokens, tokens/s, status, eval records, last eval expert stats.
- Outputs: markdown table + figure index (`summary.md`), LaTeX booktabs table
  (`summary.tex`), and four Matplotlib-only vector PDFs (`pdf.fonttype=42`,
  DejaVu Sans, Okabe-Ito colour-blind-safe palette):
  1. final validation loss (nats) vs KV-cache elements per token per layer —
     GQA and MLA lines (mean, std error bars when >1 seed at same x), MHA
     reference star, log2 x-axis;
  2. validation loss vs training tokens for the three main runs (eval curves;
     prefers `moe` and `gqa2_mla224`/primary-named main runs, per-seed lines);
  3. decode tokens/s and peak allocated memory (MiB) vs context length, panels
     side-by-side, variant colour + batch linestyle + MLA naive/absorbed lines;
  4. expert load: tokens-per-expert fraction per expert (per-layer gray lines +
     mean, uniform reference) and max load per layer (uniform=1 reference).
  Missing data produces placeholder PDFs; CLI flags `--results/--results-dir`,
  `--matching`, `--infer-json`, `--out-md`, `--out-tex`, `--out-dir`, `--out-pdf`,
  `--steps`.
- Matplotlib added to `pyproject.toml` dependencies (already in
  `requirements-colab.txt`).

### E. CPU suite and Colab scripts
- `scripts/stage4_cpu_suite.py`: builds a tiny 64-vocab synthetic manifest,
  runs the three main variants with two seeds through `colab/sweep.py` (real
  train CLI path, sync dirs, resume auto), runs `src.bench_infer` CPU tiny, runs
  `src.compare`, verifies PDFs, writes `results/stage4_cpu/results/`.
- Existing `scripts/t4_smoke.py`, `scripts/lr_pilot.py`, `src/bench_train.py`
  unchanged; new T4 work is `bench_infer` + `colab/sweep.py` commands below.

### Drive usage per run (estimate, not measured at 133.7M here)
Default model has P = 133,664,496 params. Local/sync full checkpoint stores fp32
model (4P) + AdamW moments (2 x 4P) = 12P ~= 1.60 GB (1.49 GiB); the sync
weights-only `best.pt` stores 4P ~= 0.535 GB (0.51 GiB). Two full checkpoints +
weights-only best = 28P ~= 3.74 GB (3.49 GiB), inside the 3.7 GiB
(3.97 GB decimal) sync cap; logs/summary JSONL are KB. Logs/metrics/summary and
`sync_state.json` add negligible bytes. Main 3 runs ~= 11.2 GB; the 12 optional
short-budget runs ~= 44.9 GB; all 15 ~= 56.1 GB if kept (Drive quota question).
Tiny CPU suite sync+work dirs measured 2.4 MB + 3.6 MB total.

## 3. What was verified only on CPU (and what was not run)

- All 234 tests ran on CPU fp32. No CUDA/T4 run: fp16 cached/absorbed decode on
  GPU, SDPA fp16 kernels, CUDA peak memory numbers, and real CUDA OOMs were not
  exercised. The per-row OOM handler was tested with a simulated
  `RuntimeError("... out of memory")` on CPU only.
- `bench_infer` real 512-8192 fp16 rows, batch 1/8, T4 timing/memory, 8k OOM
  behavior are **unverified until the Colab run**. CPU bench only used tiny
  8-64 context, 1-2 layers, 64 vocab.
- fp16 cache tolerance is CPU-only and relaxed (5e-2), not an exact assertion;
  fp16 weights in `bench_infer` (`model.half()`) and absorbed-vs-naive fp16
  differences are unmeasured.
- RoPE extension was tested to length 12-16 on tiny configs (context 8), not
  8192; quality with extended positions is not evaluated (random tokens only).
- Drive sync was verified against local directories emulating Drive; real Drive
  mount, cross-session disconnect, and 1.6 GB copy throughput/hash time on Drive
  were not run. `colab/run.ipynb` was validated by JSON/syntax tests, not executed
  in a Colab runtime.
- Absorbed backward gradients were not asserted; no new parameters/state keys
  was tested.
- Tiny CPU suite results are smoke only; do not compare its losses/throughput
  with the paper-scale runs.

## 4. Exact Colab commands to run on T4

Run from `/content/repo` after `colab/run.ipynb` config/mount/install/get-repo
cells (or manually):

```bash
# 0) Code + sanity gate (branch stage4)
git fetch --all --tags && git checkout stage4 && git pull --ff-only origin stage4 || true
pip install -q -r requirements-colab.txt   # does NOT reinstall torch
python -m pytest -q tests/test_golden.py tests/test_cache.py tests/test_stage4_colab.py -x

# 1) Copy shards from Drive to local disk with sha256 verification
python -m src.sharded_data copy \
  --manifest /content/drive/MyDrive/our_llm/data/manifest.json \
  --src /content/drive/MyDrive/our_llm/data \
  --dst /content/data
python -m src.sharded_data verify --manifest /content/data/manifest.json

# 2) Main runs (moe_mha mha_ref, moe_gqa / moe_mla gqa2_mla224), identical
#    hyperparameters/data seed/token budget, auto-resume, Drive sync, skip complete
python colab/sweep.py \
  --runs "moe:mha_ref:mha:123,moe:gqa2_mla224:gqa:123,moe:gqa2_mla224:mla:123" \
  --work-dir /content/work \
  --drive-root /content/drive/MyDrive/our_llm \
  --data-manifest /content/data/manifest.json \
  --matching-json /content/drive/MyDrive/our_llm/results/matching.json \
  --total-tokens 2600000000 --precision fp16 --device cuda

# 3) Optional short-budget sweep (presets gqa1_mla96,gqa3_mla352,gqa6_mla736;
#    both gqa/mla; seeds 123,456; 200M tokens default) + main runs, safe to re-run
python colab/sweep.py --include-sweep \
  --seeds 123 --sweep-seeds 123 456 \
  --work-dir /content/work \
  --drive-root /content/drive/MyDrive/our_llm \
  --data-manifest /content/data/manifest.json \
  --matching-json /content/drive/MyDrive/our_llm/results/matching.json \
  --total-tokens 2600000000 --sweep-total-tokens 200000000 \
  --precision fp16 --device cuda

# 4) Status/ETA for any run
python -m src.status --run-dir /content/work/runs/moe_mla_gqa2_mla224_s123

# 5) Inference benchmark: contexts 512-8192, batch 1/8, prefill+decode tok/s,
#    peak memory, measured cache bytes, MLA naive+absorbed, per-row OOM recorded
python -m src.bench_infer \
  --matching-json /content/drive/MyDrive/our_llm/results/matching.json \
  --presets "mha_ref:mha,gqa2_mla224:gqa,gqa2_mla224:mla" \
  --contexts 512,1024,2048,4096,8192 --batch-sizes 1,8 --decode-tokens 64 \
  --mla-decode-mode both --dtype fp16 --cache-dtype fp16 --device cuda \
  --rope-max-len 8192 --out /content/drive/MyDrive/our_llm/results/infer_bench.json

# 6) Aggregation: collect synced summaries/JSONL, write tables + PDFs
mkdir -p /content/drive/MyDrive/our_llm/results/runs
for d in /content/drive/MyDrive/our_llm/runs/*/; do
  name=$(basename "$d"); mkdir -p "/content/drive/MyDrive/our_llm/results/runs/$name"
  cp "$d/summary.json" "/content/drive/MyDrive/our_llm/results/runs/$name/" 2>/dev/null || true
  cp "$d/metrics.jsonl" "/content/drive/MyDrive/our_llm/results/runs/$name/" 2>/dev/null || true
done
python -m src.compare \
  --results-dir /content/drive/MyDrive/our_llm/results/runs \
  --infer-json /content/drive/MyDrive/our_llm/results/infer_bench.json \
  --out-md /content/drive/MyDrive/our_llm/results/summary.md \
  --out-tex /content/drive/MyDrive/our_llm/results/summary.tex \
  --out-dir /content/drive/MyDrive/our_llm/results/figures
```

The same sequence runs cell-by-cell in `colab/run.ipynb` (config cell values:
`BRANCH="stage4"`, `TOTAL_TOKENS=2_600_000_000`, `RUNS`, `SWEEP_RUNS`). Rerun
any cell after a disconnect; sweep skips complete runs and resumes incomplete
ones from the latest local/sync checkpoint. Stage 3 `scripts/t4_smoke.py`,
`scripts/lr_pilot.py`, `src/bench_train.py` commands remain as in
`STAGE3_REPORT.md`.

## 5. Open questions / not done

1. **T4 measurements pending:** all GPU/fp16 numbers, real 8k context fit,
   Drive copy speed for 1.6 GB checkpoints, and Colab notebook execution were not
   run here.
2. **Drive quota:** optional sweep keeps ~3.7 GiB per run; 15 runs ~= 56 GB. Plan
   to delete/archive sync dirs or run main 3 (~11 GB) first if the Drive quota is
   tight. No auto-delete across runs was implemented (only per-run pruning).
3. **Sweep defaults:** short-budget 200M tokens and sweep seeds {123, 456} were
   assumptions (`--sweep-total-tokens`, `--seeds`, `--sweep-seeds`, `--runs` are
   overridable in `colab/sweep.py` / notebook config cell).
4. **Benchmark fp16 weights:** `bench_infer` casts the model with `.half()` for
   `--dtype fp16`; this was not run on a T4. If kernels complain, run `--dtype
   fp32 --cache-dtype fp16` or `--dtype fp32 --cache-dtype fp32` to isolate cache
   vs compute dtype; correctness at fp16 is not asserted beyond CPU tolerance.
5. **MLA absorbed vs naive at scale:** both are implemented and agree in fp32;
   GPU speedup/regression from the wider absorbed score dim (r + rope vs head_dim)
   is unmeasured.
6. **Compare main-run selection:** loss-vs-tokens prefers `moe` + run names with
   `gqa2_mla224`/`primary` among max-token runs; if custom run names are used,
   multiple presets/seeds of a variant can appear in that panel.
7. **LaTeX table numbers** use plain digits with commas for tok/s (`1,153`);
   compile as-is or wrap in `siunitx` if desired.
8. **RoPE extension** only benchmarks random tokens; no long-context perplexity
   claim.