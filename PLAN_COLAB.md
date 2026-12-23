# PLAN_COLAB.md — turn this repo into the Colab T4 paper pipeline

Planning only; no tracked files were modified. Starting point: `CODE_REVIEW.md` (2026-12 review of the current code). Target: Google Colab, single T4 16 GB (sm_75, fp16 only, no bf16, no FlashAttention-2), ~12 GB RAM, ~78 GB local disk, Google Drive persistence, sessions that disconnect/time out.

## Summary (10 lines)

- The current repo is a 133.7M-class dense/MoE mini-GPT with MHA/GQA (one `Attention` class) and an experimental MLA; it has no real KV cache, no RMSNorm, no fp16 training, no resume and no streaming data path.
- Paper comparison needs three fixes first: RMSNorm, strict config validation (no silent GQA→MHA or ignored `--n-kv-heads`), and dropout 0 / weight-decay param groups — all variants otherwise share one code path.
- MLA geometry should stay as implemented (no q-LoRA; `nope = head_dim - rope = 32`, `v_head_dim = 32`) unless you choose otherwise; consequences are documented in §2 and Decision D3.
- Build a real incremental cache: MHA/GQA cache post-RoPE K/V at `n_kv` heads (no repeat), MLA caches only `c_kv` + shared RoPE key; implement MLA naive re-expansion and weight-absorption modes and prove equivalence.
- Enforce equal KV cache with paired presets: GQA `n_kv ∈ {1,2,3,6}` ↔ MLA `kv_lora_rank ∈ {96,224,352,736}` with `qk_rope_head_dim=32` (cache 128/256/384/768); primary pair is GQA n_kv=2 vs MLA rank 224 (256 values/token/layer); MHA (1536) is the reference.
- Matching script must instantiate real models and search `--expert-inner-dim` (step 8) to hit 133.7M total within 0.5%; current supplied MLA inner dims produce only ~117.7M (dense) / ~117.3M (MoE), so they must be re-matched.
- Data pipeline: stream FineWeb-Edu, append EOS, write resumable uint16 shards + manifest + disjoint ~10M-token validation shard, then train over memmapped shards with a deterministic no-replacement sampler and exact saved position; tokenizer choice is the biggest open decision.
- T4 training: fp16 autocast + GradScaler with fp32 master weights, gradient accumulation to 131k–262k tokens/step at context 512, SDPA (with MLA V-dim fallback), sorted MoE dispatch, atomic exact-resume checkpoints, append-only JSONL logs + summary JSON.
- Deliver a single `colab/run.ipynb` (mount/install/get repo/prepare data/copy shards/auto-resume launch/status/benchmark/compare+plot PDF), a sweep launcher and a time-budget protocol; no uv on Colab.
- Everything not measured here is marked **unverified**: Colab Python/torch versions, T4 timings/memory, SDPA on MLA V-dim 32, and tokenizer throughput estimates.

## Phase plan, dependencies and effort

Assumes one experienced engineer; includes implementation + local CPU unit tests; excludes T4 wall-clock training time and dataset download time.

| Phase | Items | Content | Depends on | Effort (h) |
|---|---|---|---|---:|
| P0 | 19, baseline | Colab requirements/relaxed pyproject; baseline audit (record real param counts/tests; no repo changes) | — | 5 |
| P1 | 1–4 | RMSNorm default; MLA flags/errors; strict config validation; dropout 0 + weight-decay groups | P0 | 15 |
| P2 | 5–8 | Real KV cache; MLA naive/absorbed; cache tests; inference benchmark + RoPE extension | P1 | 25 |
| P3 | 9–10 | Real-model parameter matching; cache presets/assertions | P1 | 8 |
| P4 | 11–13 | FineWeb-Edu shard preparation; memmap deterministic dataloader; tokenizer options/benchmark (choice D1 before full item 11) | P0 (D1) | 24 |
| P5 | 14–18 | fp16 AMP + accumulation; SDPA kernels; sorted MoE dispatch; exact resume; JSONL/summary logging | P1, P3, P4 (item 15 only needs P1) | 38 |
| P6 | 20–21 | Colab notebook/launcher/sweep/status; compare + plot; time-budget protocol | P2, P5 | 14 |
| P7 | 22 | New/updated test suite, end-to-end acceptance on CPU and T4 smoke | P2–P6 | 10 |
| **Total** | 1–22 | | | **139 h (~17.5 days)** |

Dependency graph: `P0 → P1 → P2 → P6 → P7`; `P0 → P4 → P5 → P6`; `P1 → P3 → P5`; `P1 → P5 (item 15)`; `P2,P3,P4,P5 → P7`.

## What was verified for this plan (what could and could not be run)

- **Ran (allowed, outside the repo):** a torch-only script in `/tmp` using `/tmp/tw_venv/bin/python` (Python 3.14.4, **torch 2.16.0+cpu**, `torch.cuda.is_available()==False`), importing `GPTConfig`/`GPTModel` from the repo and instantiating the six requested configs on `meta` device. No repo files were touched. Real `sum(p.numel())` / `active_param_count()` results:

| Config | total params | active params | cache values/token/layer |
|---|---:|---:|---:|
| Dense MHA (inner 2544) | 133,685,424 | 133,685,424 | 1536 |
| Dense GQA n_kv=2 (inner 3184) | 133,698,864 | 133,698,864 | 256 |
| Dense MLA rank 224 (inner 2768) | 117,691,152 | 117,691,152 | 256 |
| MoE MHA (E=4,k=2, inner 632) | 133,281,888 | 92,451,504 | 1536 |
| MoE GQA n_kv=2 (E=4,k=2, inner 792) | 133,295,328 | 82,136,304 | 256 |
| MoE MLA rank 224 (E=4,k=2, inner 688) | 117,287,616 | 72,842,208 | 256 |

- **Correction to `CODE_REVIEW.md` §8a:** its MoE *active* figures (131.3M/130.9M/115.2M) were wrong — it subtracted half of only one layer's expert parameters instead of all 21 layers. The real `active_param_count()` values are **92,451,504 / 82,136,304 / 72,842,208** (above). Totals and dense figures match the analytic ones. Use the real counts below for matching/FLOPs.
- **Could not run pytest:** `/tmp/tw_venv` has only torch (+ its deps); `pytest`, `numpy`, `regex`, `tqdm`, `pypdf`, `python-docx`, `ebooklib`, `lxml` are absent; `ensurepip`/`pip` are not present in that venv, and I did not run `uv` (per your earlier instruction). The repo `.venv/` is empty. Static inventory: 105 `def test` functions in 10 files; pass/fail is **unverified**.
- **No GPU:** `torch.cuda.is_available()` is false and `nvidia-smi` is absent; no T4 timing, memory, SDPA, or Colab-runtime version claims were measured (**unverified**). Tokenizer throughput numbers below are estimates, also **unverified**.

---

## A. Correctness vs the paper

### 1. Replace LayerNorm with RMSNorm (item 1)

- **Files/functions:** `src/LLM_arch/layers.py`: add `RMSNorm(emb_dim, eps=1e-6)`; `src/LLM_arch/model.py`: `TransformerBlock.__init__` and `GPTModel.__init__` use a `make_norm(cfg)` factory for `norm1`, `norm2`, `final_norm`; `src/LLM_arch/config.py`: add `norm_type: str = "rmsnorm"`; `src/train.py`: `parse_args`, `build_config`, metrics config.
- **New CLI flags:** `--norm {rmsnorm,layernorm}` default `rmsnorm` (LayerNorm kept only as an ablation path).
- **Design:** `RMSNorm.forward`: `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * self.scale`; learnable `scale` initialized to ones; **no shift/bias**; `eps=1e-6` (config field `norm_eps` default `1e-6`). Applied to block norms and final norm. Param delta vs current at d=768/L=21: −33,024 params (removed shifts; matching script re-runs real counts).
- **Acceptance test:** test matches reference formula and `torch.nn.RMSNorm` (if available) within 1e-6; default model has no `shift` params; `--norm layernorm` reproduces previous parameter count; default model still builds and trains a tiny 2-step smoke run.
- **Effort:** 3 h.

### 2. Keep MLA geometry; optional `c_kv` RMSNorm; fix `--pos learned` (item 2)

- **Files/functions:** `src/LLM_arch/mla.py`: `MultiHeadLatentAttention.__init__` adds optional `kv_norm: RMSNorm | None`; `forward` applies `c_kv = self.kv_norm(c_kv)` **after** `W_dkv` and before `W_uk`/`W_uv`, and the cache stores post-norm `c_kv`; `src/LLM_arch/config.py`: add `mla_kv_norm: bool = False`, raise `ValueError` when `attn_impl=="mla"` and `pos_encoding!="rope"`; `src/train.py`: `--pos` validation; `tests/test_mla.py`.
- **New CLI flags:** `--mla-kv-norm` (store_true, default `False`).
- **Design / consequences:** Keep full-rank queries (no `W_dq`/`W_uq`), `nope = head_dim - qk_rope_head_dim = 32`, `v_head_dim = nope = 32`. At d=768, 12 heads, rank 224, rope 32: MLA attention = 1,254,144 params vs GQA(n_kv=2) 1,377,024 vs MHA 2,360,064; `out_proj` input is 384 (not 768); scores scale by `1/sqrt(64)`; cache is 256 values/token/layer. Consequences: body params saved vs GQA are spent back into the FFN by the matcher; MLA has lower V/output compute but an extra latent up-projection (`W_uk`/`W_uv`) that naive decoding repeats each step; no query low-rank bottleneck, so MLA is "full-rank-query MLA", not DeepSeek-V2's compressed-query variant. With `--pos learned` + `--attn mla`, `GPTConfig.__post_init__` raises a clear error instead of constructing unrotated rope projections. Optional `--mla-kv-norm` follows DeepSeek-V2's latent norm; default off preserves the existing full-rank MHA-reduction test.
- **Acceptance test:** `--attn mla --pos learned` raises `ValueError`; kv-norm off: existing `test_mla_full_rank_reduces_to_mha` still passes; kv-norm on: manual formula test and output finite; MLA cache accounts unchanged when norm is scale-only (d params only, not in cache).
- **Effort:** 5 h.

### 3. Remove silent config mutation; remove dead `capacity_factor` (item 3)

- **Files/functions:** `src/LLM_arch/config.py`: delete `capacity_factor` field and its validation; remove the `gqa→mha` rewrite in `__post_init__`; validate `mha => n_kv_heads == n_heads`, `gqa => n_kv_heads is not None and n_kv_heads < n_heads and n_heads % n_kv_heads == 0`, `mla => n_kv_heads must be None` (change type to `int | None`; MLA sets `None`); `src/train.py:build_config`: reject `--n-kv-heads` if supplied with `--attn mha` or `--attn mla`; for mha set `n_kv_heads = n_heads`; for gqa if None either require explicit `--n-kv-heads` or keep documented default 3 (recommend keep default 3 but presets always explicit); `src/compare.py`: handle `n_kv_heads is None` as `--`.
- **New CLI flags:** none; behavior change to existing `--n-kv-heads` (default `None`).
- **Design:** Silent fallbacks are replaced by explicit errors naming the conflict:
  - `GPTConfig(attn_impl="gqa", n_kv_heads=n_heads)` → `ValueError`;
  - `--attn mha --n-kv-heads 2` → error (omit `--n-kv-heads` for MHA);
  - `--attn mla --n-kv-heads 2` → error (MLA has no KV heads);
  - `capacity_factor` removed from `config.to_dict()` and docs/AGENT; token dropping is intentionally not implemented because it would confound equal-token comparisons.
- **Acceptance test:** all four cases raise; existing `test_gqa_with_full_kv_heads_derives_mha` is replaced by a `raises` test; `GPTConfig(...)` from a config dict without `capacity_factor` works; `compare.py` handles MLA `None`.
- **Effort:** 3 h.

### 4. Dropout 0.0 default; weight-decay parameter groups; identical init (item 4)

- **Files/functions:** `src/LLM_arch/config.py`: `drop_rate: float = 0.0`; `src/train.py`: `parse_args` default `--drop-rate 0.0`, new `build_param_groups(model, weight_decay) -> list[dict]` used in `train_model`; `tests/test_model.py`, `tests/test_train.py`.
- **New/changed CLI flags:** `--drop-rate` default `0.0` (was `0.1`); `--weight-decay` stays `0.01` in code unless Decision D5 chooses `0.1` (recommended default `0.1` for the paper runs); `--beta2` default `0.95`.
- **Design:** `build_param_groups`: decay group = `nn.Linear.weight` tensors (attention projections, FFN/experts, router gate, `out_head`); no-decay group = all biases (`*.bias`), `nn.Embedding.weight` (tok/pos embedding), and norm `scale`/`shift`. Assert every parameter appears in exactly one group and group counts are logged. Init stays `normal(0, 0.02)` for Linear/Embedding, zero biases, ones for norm scale (`model.py:112-119`); no variant-specific init. Default dropout 0 for all training; dropout stays configurable for ablation; all variants share the same value.
- **Acceptance test:** group partition test (sum of group params == total; embeddings/norms/biases in zero-decay group; linear weights in decay group); default model `drop_rate == 0.0`; two runs with same seed produce identical initial parameter checksums across variants except attention weights shapes.
- **Effort:** 4 h.

---

## B. Real KV cache and inference benchmark

### 5. Incremental decoding with a real cache for MHA, GQA, MLA (item 5)

- **Files/functions:** new `src/LLM_arch/cache.py`: `class KVCache` with `__init__(cfg, batch_size, max_seq_len, dtype=torch.float32, device=None)`, `layer(i)`, `nbytes()`, `reset()`; `LayerCache` dataclass with `k`, `v` (MHA/GQA) or `c_kv`, `k_pe` (MLA); `src/LLM_arch/attention.py`: `Attention.forward(self, x, position_offset=0, cache=None, use_cache=False)`; `src/LLM_arch/mla.py`: `MultiHeadLatentAttention.forward(self, x, position_offset=0, cache=None, use_cache=False, absorbed=False)`; `src/LLM_arch/model.py`: `GPTModel.forward(self, in_idx, position_offset=0, cache=None, use_cache=False, absorbed=False)` and a `decode` helper if needed; `src/LLM_arch/rope.py`: extend/grow cos/sin tables (`ensure_len(n)`) or configure `rope_max_len`; `tests/test_cache.py`.
- **New CLI flags:** `--cache-dtype {fp32,fp16}` (inference/benchmark scripts; default `fp16` for benchmark, `fp32` for tests); `--rope-max-len` default `None` (None → `context_length`; benchmark sets `8192`); `--max-seq-len` optional alias; no cache on the training path.
- **Design:**
  - **MHA/GQA:** pre-RoPE projections as now; RoPE at positions `[offset, offset+T)`; cache stores **post-RoPE K and V at `n_kv` heads only** (`(B, n_kv, max_seq_len, head_dim)`) — never the repeated K/V. For attention, read `k_cache[:, :, :cur_len]`, `v_cache[:, :, :cur_len]`; GQA uses `enable_gqa` or expands/repeats only the view used in the score kernel (no persistent repeated cache). Prefill writes `T` positions; single-token decode writes slot `cur_len` and attends to `0..cur_len` (no causal mask needed for one query at the end; chunked decode uses an offset-aligned causal mask). Fix the existing `mask[:T,:T]` assumption by building an offset-aware mask helper.
  - **MLA:** cache only `c_kv` (`(B, max_seq_len, kv_lora_rank)`) and the shared post-RoPE `k_pe` (`(B, max_seq_len, rope_head_dim)`). Naive mode re-expands `k_nope = W_uk(c_kv_cached)` and `v = W_uv(c_kv_cached)` for all cached positions each step (or for new positions plus cached expanded? Requirement is cache latent + rope key only, so re-expand from latent each step). Store post-norm `c_kv` if `--mla-kv-norm` is on.
  - **Dtype:** cache tensors allocated in `cache_dtype`; on read cast to current compute dtype (`q.dtype`); use fp16 on T4 to demonstrate memory, fp32 for equivalence tests.
  - **Long-context support:** decouple RoPE table length from training `context_length` (`rope_max_len`), remove/relax the `position_offset + n_tokens > context_length` raise for inference-only paths (or set model's attention max to `rope_max_len`), and compute masks dynamically so 512→8k benchmark works without retraining; weights/params unchanged.
  - **Cache accounting:** `KVCache.nbytes()` returns measured sum of tensor storage; keep `cache_values_per_token()` as the formula for tests.
- **Acceptance test:** covered in item 7; additionally check cache shapes: GQA layer cache has `n_kv` head axis (not `n_heads`), MLA layer has exactly 2 tensors (`c_kv`, `k_pe`) and no expanded K/V; `reset()` returns nbytes to zero; dtype cast works.
- **Effort:** 10 h.

### 6. MLA decoding: naive vs absorbed (item 6)

- **Files/functions:** `src/LLM_arch/mla.py`: factor `_naive_decode_attention(q_nope, q_pe, c_kv, k_pe, ...)` and `_absorbed_decode_attention(...)`; add `prepare_absorbed_weights()` (returns per-head reshaped `W_uk` and `W_uv @ out_proj` slices; no new `nn.Parameter`, no state_dict change); `forward(..., absorbed: bool)`; `tests/test_mla_absorbed.py`.
- **New CLI flags:** `--mla-decode-mode {naive,absorbed,both}` default `both` in `src/bench_infer.py`.
- **Design (math):** naive: `k_nope = W_uk(c_kv)`, `v = W_uv(c_kv)`, scores `(q_nope·k_nope + q_pe·k_pe)/sqrt(head_dim)`, output `attn @ v` then `out_proj`. Absorbed: per head reshaped `W_uk_h: (d_nope, r)`, `W_uv_h: (r, v)`, `out_proj_h: (v, d)`; absorb into query `q_abs_h = q_nope_h @ W_uk_h` `(..., r)`, attend `score_h = (q_abs_h·c_kv + q_pe_h·k_pe)/sqrt(head_dim)`; latent context `z_h = attn_h @ c_kv` `(..., r)`; final `y = sum_h z_h @ (W_uv_h @ out_proj_h)` (or equivalently project `z_h` by `W_uv_h` then `out_proj`); cache still only `c_kv` + `k_pe`. Absorbed scores have dimension `r + rope = 256` vs naive `nope + rope = 64`, so absorbed trades up-projection FLOPs for wider attention; report both in benchmark. Note `sqrt(head_dim)` scaling remains `sqrt(64)` (the original QK dim), not `sqrt(256)`.
- **Acceptance test:** with identical weights and cached sequence, naive and absorbed logits agree within fp32 tolerance (e.g. `atol=1e-5, rtol=1e-4` for small random model) for prefill and for multi-step decode; gradients/backward from absorbed loss match naive (optional but include); absorption adds zero trainable parameters and `state_dict()` keys are unchanged; fp16 mode differences are reported but not asserted exact.
- **Effort:** 8 h.

### 7. Cache and absorption tests (item 7)

- **Files/functions:** new `tests/test_cache.py` (and `tests/test_mla_absorbed.py` from item 6); helper `full_vs_cached_logits(cfg, prompt, decode_steps)`; `tests/conftest.py` may add CPU-friendly tiny fixtures.
- **New CLI flags:** none (pytest).
- **Design:** (a) logits from prefill+incremental decode must equal one full forward pass on the concatenated sequence in fp32 (tolerance ~1e-5) for MHA, GQA (n_kv=2), MLA naive, MLA absorbed; cover batch 1 and 2, prompt length 4–8, decode 3–5 tokens, and `position_offset` non-zero; (b) measured `cache.nbytes()` equals `cache_values_per_token() * dtype_size * tokens * num_layers` exactly for fp32 and fp16 caches, and equals `kv_cache_bytes()`-equivalent for attention layers; (c) GQA cache has `n_kv` heads and is post-RoPE (compare with repeated full-pass K); (d) MLA cache contains only c_kv + k_pe; (e) causal masking during cached prefill blocks future tokens.
- **Acceptance test:** all new cache tests pass on CPU fp32; run them in CI/pytest without GPU; a skipped-on-no-CUDA test covers fp16 cache tolerance.
- **Effort:** 3 h.

### 8. Inference benchmark script (item 8)

- **Files/functions:** new `src/bench_infer.py` (`python -m src.bench_infer`): `bench_one(model, cache, prompt_len, decode_tokens, batch_size, device)`, `main(argv)`; consumes matched configs/presets and checkpoints; outputs JSON; optional `scripts/bench_infer.sh`.
- **New CLI flags:** `--preset {none,gqa1_mla96,gqa2_mla224,gqa3_mla352,gqa6_mla736,mha_ref}` default `none`; `--variant {mha,gqa,mla}` default `gqa`; `--matching-json results/matching.json`; `--checkpoint path` optional (random init if omitted; speed/memory only); `--contexts 512,1024,2048,4096,8192` (default list); `--batch-sizes 1,8`; `--decode-tokens 64`; `--dtype {fp16,fp32}` default `fp16`; `--cache-dtype {fp16,fp32}` default `fp16`; `--rope-max-len 8192`; `--warmup 5`; `--device cuda`; `--seed 123`; `--out results/infer_bench.json`.
- **Design:** for each (variant/preset, context, batch): build/load model, allocate `KVCache` with `max_seq_len=context` (or max+decode), random token ids `torch.randint(0, vocab, (batch, context))`; warmup; prefill full prompt with cache, synchronized timing; decode `decode_tokens` single tokens; record `prefill_s`, `prefill_tok_s`, `decode_s`, `decode_tok_s`, `peak_memory_allocated_bytes`, `peak_memory_reserved_bytes` (`torch.cuda.reset_peak_memory_stats` per cell), `cache_bytes` (`cache.nbytes()`), `cache_elements_per_token_per_layer`, dtype/batch/context, GPU name, torch version; `OOM` caught per row and recorded; no quality claims (random tokens). CPU smoke test uses tiny config/context 16.
- **Acceptance test:** unit test runs `bench_one` on CPU with tiny config and asserts JSON schema and `cache_bytes == formula`; T4 run of 512–8k fp16 batch 1/8 for all variants is **unverified until hardware run**; 8k must fit or row records OOM.
- **Effort:** 4 h.

---

## C. Equal cache and equal parameters

### 9. Real-model parameter matching script (item 9)

- **Files/functions:** new `src/match_configs.py`: `build_model_for(variant, n_kv_heads, kv_lora_rank, expert_inner_dim, cfg_base, device="meta") -> GPTModel`; `param_count_for(...) -> int`; `match_inner_dim(target_params, variant, ..., inner_step=8, lo=64, hi=8192) -> dict`; `active_and_flops(model) -> (active, 6*active)`; `main(argv)`; output JSON + Markdown.
- **New CLI flags:** `--target-params 133700000`; `--inner-step 8`; `--inner-min 64`; `--inner-max 8192`; `--vocab-size 1256` (or read from data manifest; must be the same for all variants); `--models {dense,moe,both}` default `both`; `--variants {mha,gqa,mla}` default all; `--n-kv-heads-list 1,2,3,6`; `--kv-lora-ranks 96,224,352,736`; `--qk-rope-head-dim 32`; `--n-experts 4`; `--top-k 2`; `--rope-base 10000`; `--max-diff-pct 0.5`; `--strict` (exit nonzero if any row exceeds target tolerance); `--out results/matching.json`; `--out-md results/matching.md`; `--device meta` (meta for speed; optional `cpu` verification).
- **Design:** instantiate the **actual** `GPTModel` (not a formula) with the same fixed dims as the paper (`emb_dim=768`, `n_heads=12`, `n_layers=21`, `context_length=512` or training ctx, RMSNorm, dropout 0, untied embeddings, vocab size) and the variant-specific attention settings; search `expert_inner_dim` on the monotonic step-8 grid nearest to target (binary search or monotone scan); report table row: `model_type` (dense/MoE), `variant`, KV setting (`n_kv_heads` or `kv_lora_rank`), `expert_inner_dim`, `total_params`, `active_params`, `cache_elements_per_token_per_layer`, `flops_per_token_6x_active`, `diff_params`, `diff_pct`. Dense granularity at step 8 is `21*(2*768*8+8)=258,216` (0.19%); MoE 4-expert granularity is 4× that = 1,032,864 (0.77%), so nearest-row residual ≤0.39% — within the 0.5% target if the target is reachable in range. Note active params for MoE differ substantially across variants even at equal total (real current run: MHA 92.45M, GQA 82.14M, MLA 72.84M; re-run after RMSNorm/vocab/matching and report in the paper).
- **Acceptance test:** for each requested config, `abs(total-target)/target <= 0.005` (or explicit flag failure with reason); real `sum(p.numel())` under `--device cpu` agrees with `--device meta`; output includes all columns including `6*active`; tests use a small target and tiny dims for speed; results/MD generated reproducibly.
- **Effort:** 5 h.

### 10. Cache presets with equality assertions (item 10)

- **Files/functions:** new `src/LLM_arch/presets.py`: `CACHE_PRESETS` table, `PRIMARY_PRESET = "gqa2_mla224"`, `MHA_REFERENCE`; `assert_cache_pair(preset)`; `preset_attention_args(preset, variant) -> dict`; `resolve_preset(preset, variant, matching: dict) -> GPTConfig`; `src/train.py:build_config` and `src/bench_infer.py` accept preset/matching; tests/test_presets.py.
- **New CLI flags:** `--cache-preset {none,gqa1_mla96,gqa2_mla224,gqa3_mla352,gqa6_mla736,mha_ref}` default `none`; `--matching-json results/matching.json` default that path; `--variant {mha,gqa,mla}` (or reuse `--attn`) default `gqa`; `--attn` still allowed and must agree with preset if both given.
- **Design:** presets (rope dim 32, head_dim 64, 12 heads):

| Preset | GQA n_kv | GQA cache | MLA kv_lora_rank | MLA cache | Match assertion |
|---|---:|---:|---:|---:|---|
| `gqa1_mla96` | 1 | 128 | 96 | 128 | `2*n_kv*64 == rank+32` |
| **`gqa2_mla224` (primary)** | **2** | **256** | **224** | **256** | asserted in config/tests |
| `gqa3_mla352` | 3 | 384 | 352 | 384 | asserted |
| `gqa6_mla736` | 6 | 768 | 736 | 768 | asserted |
| `mha_ref` | 12 (MHA) | 1536 | — | — | reference only |

  Preset resolution fills `n_kv_heads` for GQA, `kv_lora_rank` + `qk_rope_head_dim=32` for MLA, pulls matched `expert_inner_dim` for (model type, variant, preset) from `matching.json`, and asserts `block.att.cache_values_per_token()` equality for GQA/MLA pairs. `mha_ref` uses n_kv=12 and is not paired. Presets also provide `assert_same_except_attention(cfg_a, cfg_b)` to enforce that every non-attention field (norm, dropout, init seed, LR, data seed, weight decay, batch/context, optimizer) matches across variants.
- **Acceptance test:** all four pairs assert equal cache values (128/256/384/768); primary pair is 256; `assert_same_except_attention` passes for matched presets and fails when any non-attention field differs; `--preset gqa2_mla224 --attn mla` resolves the MLA config with rank 224 and matched inner dim; mismatched explicit CLI args raise.
- **Effort:** 3 h.

---

## D. Data pipeline for ~2.6B tokens

### 11. `prepare_data` streamed, sharded, resumable (item 11)

- **Files/functions:** new `src/prepare_data.py`: `iter_documents(dataset_spec, skip_docs)`, `assign_split(doc_id, val_ratio) -> "train"|"val"`, `encode_document(text, tokenizer, eos_id)`, `write_shard(path, tokens, dtype)` (temp+fsync+rename), `load_manifest/validate_manifest`, `prepare_dataset(args)`; `src/data_format.py` shared constants (`README`/manifest schema, `read_manifest`); tests use synthetic iterable.
- **New CLI flags:** `--dataset HuggingFaceFW/fineweb-edu`; `--dataset-config sample-10BT`; `--split train`; `--out-dir /content/drive/MyDrive/our_llm/data`; `--max-tokens 2600000000`; `--val-tokens 10000000`; `--shard-tokens 100000000`; `--tokenizer {hf,repo-bpe,tiktoken}` (default per Decision D1); `--tokenizer-path <dir/tokenizer.json>`; `--vocab-size 8192`; `--eos-token-id <id>`; `--seed 123`; `--dtype {auto,uint16,uint32}` default `auto`; `--resume` default true; `--overwrite` default false; `--limit-docs` optional for smoke; `--num-proc 4`; `--doc-batch 1024`.
- **Design:** stream via `datasets.load_dataset(..., streaming=True)` (no full download; dataset config name **unverified** against the live dataset card). Assign validation documents deterministically by doc id/URL hash (e.g. `sha1(doc_id) % 10000 < 100` → val) until `--val-tokens` reached; never put the same doc in both splits. Tokenize documents with the chosen tokenizer, append the EOS/document-separator token id after every document, write token ids as little-endian `.bin`: `uint16` when `vocab_size <= 65535`, else `uint32` (`--dtype auto`). ~2.6B tokens at uint16 = ~5.2 GB train + ~20 MB val; shard size 100M tokens (~200 MB each, ~26 train shards). Atomic manifest (`manifest.json`) fields: `format_version`, `dtype`, `vocab_size`, `eos_token_id`, `tokenizer_hash` (sha256 of tokenizer files/config), `dataset`, `dataset_config`, `split`, `seed`, `train_tokens`, `val_tokens`, `shards: [{path, tokens, bytes, sha256}]`, `val_shard`, `status` (`in_progress`/`complete`), `resume_state` (last doc index/id + counts), `created_at`. After each completed shard: fsync shard, atomic write manifest (tmp+replace). On restart: if manifest params match, verify existing shard sizes/hashes, skip them, seek streaming iterator past `skip_docs` (or last doc id) and continue; if `--overwrite` false and manifest complete, exit 0. Idempotent and resumable.
- **Acceptance test:** synthetic fake dataset tests (no network): EOS appended exactly once per document; val docs disjoint from train by doc id; dtype auto picks uint16/uint32 based on vocab; simulated kill after shard 1 then resume produces identical token stream and manifest as an uninterrupted run; second run is a no-op; corrupted/missing shard triggers error or rebuild; manifest hash mismatch raises. On Colab, run once to Drive (small smoke with `--limit-docs 1000` first), then copy to local disk and verify sha256; throughput and total prep hours recorded.
- **Effort:** 10 h.

### 12. Memmapped deterministic dataloader with exact position (item 12)

- **Files/functions:** new `src/sharded_data.py`: `ShardManifest.from_file(path)` (validates hashes/shards); `MMapShards(manifest, split="train")` (`np.memmap` dtype/mode `'r'`); `WindowSampler(total_windows, seed, epoch)` (`permutation` with `np.random.Generator(np.random.PCG64(seed+epoch))`); `ShardedBatchLoader(manifest, context_length, micro_batch, grad_accum, seed)` with `next_optimizer_step() -> list[(input,target)]`, `state_dict()`, `load_state_dict()`, `next_val_batch()`; helper `copy_shards_local(manifest, src_dir, dst_dir)` verifying sha256; tests/test_sharded_data.py.
- **New CLI flags (in train):** `--data-manifest <path/manifest.json>`; `--context-length 512`; `--micro-batch 8` (alias/rename of `--batch-size`); `--grad-accum 32`; `--global-batch-tokens 131072` (if >0 derive/validate accum; `0` uses `--grad-accum`); `--data-seed 123` (defaults to `--seed`; stored in config/metrics); `--val-tokens 262144` or `--val-batches 64` for per-eval validation; `--local-data-dir` optional; `--verify-shards` store_true.
- **Design:** setup converts tokens to logical windows of `context_length` target tokens with `stride = context_length` (input `[s:s+T]`, target `[s+1:s+T+1]`, so each window uses T+1 tokens; windows never cross a shard boundary; shard boundary positions are EOS-separated documents). Each epoch uses a deterministic permutation of all windows (for 2.6B/512 ≈ 5.08M windows, int64 permutation ≈ 41 MB — acceptable; if using a larger window count, use a deterministic stateless permutation/Feistel to avoid memory). Batch order depends only on `(manifest hash, data_seed, context_length, micro_batch, grad_accum, epoch, cursor)` — identical across variants for the same seed, no sampling with replacement, no duplicates within an epoch. `state_dict()` = `{epoch, cursor_steps, data_seed, manifest_hash, context_length}` saved at optimizer-step boundaries; `load_state_dict()` resumes exactly at the next unconsumed batch; epoch rollover reshuffles with `seed+epoch`. Validation uses a fixed ordered prefix of the val shard (same batches for all variants; deterministic). `copy_shards_local` copies from Drive to `/content/data`, checks sha256/bytes before training.
- **Acceptance test:** same seed produces identical batch sequence in two loaders (and across two model variants); state save mid-epoch + restore yields identical next K batches and exact token counts; all windows unique in an epoch (no replacement) and count equals floor((tokens-1)/T); different seed differs; no window spans shards; val batches identical every call; manifest/hash mismatch raises; copy verification catches corrupt file.
- **Effort:** 8 h.

### 13. Tokenizer options — do not decide yet (item 13)

- **Files/functions:** `src/tokenizer.py` (keep; if option (a), add `FastBPETokenizer`/rank-priority encoder or `src/fast_tokenizer.py`); `scripts/bench_tokenizer.py` (`python -m scripts.bench_tokenizer` or `src/bench_tokenizer.py`) measuring throughput on a 10 MB corpus sample; `src/prepare_data.py` tokenizer adapters `get_tokenizer(kind, path, vocab_size, eos_id)`; manifest tokenizer hash.
- **New CLI flags (benchmark):** `--sample-mb 10`; `--tokens 2000000`; `--kinds repo-bpe,hf,tiktoken`; `--out results/tokenizer_bench.json`.
- **Design / options to present (all throughput numbers are approximate and unverified until benchmarked on Colab CPU):**

| Option | Training / integration | Throughput estimate | Vocab / parameter effect | Cost/deps | Notes |
|---|---|---|---|---|---|
| (a) Repo BPE trainer + fast encoder (rank-priority merging, caching, multiprocessing) | Own BPE trainer on corpus sample; new merge-rank/priority encoder in Python; parallelize docs | Current naive encode ~600 chars/s (`AGENT.md`); rank-priority + caching + 2–4 procs likely 10k–100k tokens/s (unverified); 2.6B tokens ≈ 7–72 h single core | vocab 1256 (+EOS → 1257); embedding+head `2*V*768` = 1.93M (1.4% of 133.7M); body stays ~131.8M | 8–14 h coding; no new dep; risk of slow Python loops | Keeps paper "from scratch" tokenizer; EOS must be added as a new id; training on tiny 441 KB corpus is not representative; needs own merge-priority encoder correctness tests |
| (b) HF `tokenizers` (Rust) BPE | Train BPE on a 100–500 MB FineWeb-Edu sample; save `tokenizer.json`; encode with `encode_batch` multiprocessing | Training minutes–tens of minutes; encoding ~0.5–5M tokens/s/core (unverified); 2.6B tokens ≈ 10–90 min single core, 5–25 min with 4 procs | Choose vocab: 4096 → 6.29M embed/head (4.7% of total); 8192 → 12.58M (9.4%); 16384 → 25.17M (18.8%); 32k → 49.15M (36.8%). Matcher re-finds inner dim at 133.7M, so body shrinks as vocab grows | 3–5 h integration; dependency `tokenizers` (Rust wheel on Colab Linux); network only to train/load | **Recommended**: fast, standard BPE, special tokens/EOS easy; vocab 4096–8192 recommended to avoid embedding-heavy 133.7M model |
| (c) `tiktoken` GPT-2 BPE (vocab 50,257) | No tokenizer training; load GPT-2 BPE ranks file; encode | ~1–10M tokens/s (unverified); 2.6B tokens ≈ 1–10 min | Embedding+head = 77.19M = **57.7%** of 133.7M; body only ~56M at equal total; EOS id 50256 exists | 2–4 h; dependency `tiktoken`; BPE file download/cache | Fastest/simplest, but huge vocab consumes most of the 133.7M budget and is off-domain; not recommended for a small equal-parameter comparison unless tokenizer speed dominates |

- **Recommendation (for Decision D1):** (b) HF tokenizers BPE, trained on a 200–500 MB FineWeb-Edu sample, vocab **8192** + EOS (fallback 4096 if the paper wants more body capacity; avoid 32k/50k for a 133.7M model). Keep (a) as a stretch if "our own BPE" is a hard paper requirement; (c) only as a baseline/sanity check. Distinguish token-count budget: with a larger vocab the same 2.6B tokens cover more raw text and sequence positions are fewer per document, so report tokens and bytes/text seen; use the same tokenizer across all variants.
- **Acceptance test:** benchmark script reports tokens/s and chars/s on the same 10 MB sample for all three; pick the winner; round-trip/EOS tests for chosen tokenizer (decode(encode(text)) == text for valid UTF-8, EOS id in vocab, ids < vocab_size); manifest records tokenizer hash and vocab size; matching script rerun with chosen vocab.
- **Effort:** 6 h (analysis + benchmark prototypes; final adapter integration counted in item 11).

---

## E. Training system for the T4

### 14. fp16 autocast + GradScaler; accumulation; context 512; LR schedule (item 14)

- **Files/functions:** `src/train.py` (extend `train_model`, `parse_args`, `lr_lambda`, new `train_step`/`micro_step` helpers), optionally `src/amp_utils.py`; `src/LLM_arch/config.py` unchanged except defaults; tests/test_train.py.
- **New CLI flags:** `--precision {fp32,fp16}` default `fp16` (CPU tests pass `--precision fp32`; fp16 requires CUDA or is validated); `--context-length 512`; `--micro-batch 8` (keep `--batch-size` as alias, default 8); `--grad-accum 32`; `--global-batch-tokens 131072` (default; if >0 derive `grad_accum = global/(micro*ctx)` and require exact division/OOM fallback adjusts micro and recomputes accum; `0` means use `--grad-accum` directly); `--total-tokens 2600000000` (derive `steps = ceil(total/(micro*accum*ctx))`; `--steps` optional override, default 200 only when `--total-tokens` not set); `--lr 3e-4`; `--lr-min-frac 0.1`; `--warmup-steps 500` (or `None` → `max(1, round(0.025*steps))`); `--beta1 0.9`; `--beta2 0.95`; `--weight-decay` default `0.01` code / recommended `0.1` (D5); `--grad-clip 1.0`; `--compile` store_true default False; `--device cuda` for Colab; `--eval-every 500` (or `--eval-every-tokens 65000000`); `--eval-batches`/`--val-tokens 262144`.
- **Design:**
  - Model params remain fp32 master weights; forward/backward under `torch.amp.autocast("cuda", dtype=torch.float16)`; loss computed from float logits (`F.cross_entropy(logits.float(), targets)`), aux loss kept fp32 and added as `ce + cfg.aux_loss_coef * aux`.
  - Optimizer: AdamW with `build_param_groups` (item 4), betas (0.9, 0.95); `GradScaler("cuda")` for fp16: per micro-batch `scaler.scale(loss / grad_accum).backward()`; after `grad_accum` micro-batches `scaler.unscale_(optimizer)`, `clip_grad_norm_(..., grad_clip)`, `scaler.step(optimizer)`, `scaler.update()`, then step scheduler only if `scaler.get_scale() >= scale_before` (so an overflow-skipped step doesn't advance LR); log overflow count. `zero_grad(set_to_none=True)` after optimizer step. Accumulate micro-batches with the next `grad_accum` batches from the data loader; tokens per optimizer step = `micro_batch * grad_accum * context_length` (131,072 default: 8×32×512; alternative 262,144 = 8×64×512 or 16×32×512).
  - LR schedule: linear warmup then cosine to `lr * lr_min_frac` (not zero); proposed defaults: peak `3e-4`, warmup 500 steps (≈2.5% of 19,837 steps at 132k tokens/step for 2.6B; 500 ≈6.5% for 1B at 131k; alternatively derive as 2.5% of steps), cosine min 10% of peak, all variants identical; if micro-batch changes, global tokens/step and step count change -> warn/keep LR same and record; ETA/status accounts. Justification: 3e-4 is a standard peak for ~100–150M LMs with AdamW at 100k+ token global batches; warmup ~2% avoids early instability; 10% cosine tail avoids zero-LR plateau; exact optimum is empirically verified on a 100–200-step smoke run before formal runs and then frozen.
  - `--compile`: wrap model with `torch.compile` only if flag set; keep off default until T4+MoE test; record flag in config/metrics.
  - No flash-attention-2 (sm_75 unsupported); use item 15 SDPA path.
- **Acceptance test:** CPU fp32 unit: gradient accumulation 2 micro-batches equals one combined batch loss/grads (same seed, dropout 0); `tokens_seen` per optimizer step equals `micro*accum*ctx`; LR lambda at step 0/warmup/end matches formula including min LR; overflow-skip unit test with a forced inf scalar preserves scheduler step; a 20-step tiny smoke with `--precision fp32` runs; T4 fp16 smoke (20 steps, finite loss, memory logged) is **unverified until T4**.
- **Effort:** 10 h.

### 15. SDPA kernels for training, with GQA and MLA fallbacks (item 15)

- **Files/functions:** new `src/LLM_arch/sdpa.py` (`def sdpa_attention(q, k, v, is_causal, dropout_p=0.0, enable_gqa=False, kernel="sdpa") -> Tensor`, fallback logic); `src/LLM_arch/attention.py` and `mla.py` call wrapper; `src/LLM_arch/config.py`: `attn_kernel: str = "sdpa"`; `src/train.py`: flag and config pass-through; `tests/test_sdpa.py`.
- **New CLI flags:** `--attn-kernel {sdpa,manual}` default `sdpa` (manual retained for reference/fallback and cache-offset tests).
- **Design:** training prefill uses `F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=cfg.drop_rate if training else 0.0, enable_gqa=...)` with shapes `(B,H,T,hd)`. GQA: pass `q` with H heads and `k/v` with `n_kv` heads using `enable_gqa=True` if available; otherwise expand/repeat only as needed (avoid persistent repeat); no `repeat_interleave` materialization in the cache/training path where supported. MLA: q/k head dim = 64 (`nope 32 + rope 32`) and v head dim = 32; **verify on Colab torch/T4 whether SDPA accepts `E=64 != Ev=32`** (unverified); if not, fallback pads V with zeros to 64, calls SDPA, slices the first 32 dims before `out_proj` (mathematically identical), or uses manual attention when `--attn-kernel manual`. Cache decoding uses an explicit offset-aligned additive mask (not `is_causal=True`) because query length != key length; single-token decode needs no mask (all cached keys ≤ current position). `dropout_p` uses SDPA's fused dropout; with default dropout 0 no difference. Wrapper records which path was used in metrics/logs.
- **Acceptance test:** SDPA vs manual logits agree in fp32 for MHA, GQA(n_kv=2), MLA (prefill causal, tiny random model, tolerance 1e-5); MLA V-dim fallback equivalence test (pad/slice vs manual); test `enable_gqa` availability guard; T4 verification script `scripts/check_sdpa_t4.py` prints dtype/torch version, checks MLA E=64/Ev=32 support, compares against manual, and measures time/memory for 512 context (**unverified**).
- **Effort:** 6 h.

### 16. MoE sort-by-expert dispatch with stats (item 16)

- **Files/functions:** `src/LLM_arch/moe.py`: keep `Router`/`load_balancing_loss`; add `def dispatch_sorted(flat_x, top_idx, top_probs, experts, n_experts) -> Tensor` and `compute_router_stats(all_probs, top_idx, n_experts) -> dict`; change `MoE.forward` to sorted dispatch by default, keep old loop as `forward_loop_reference` for tests; `MoE.last_stats`; `model.py:GPTModel.forward` aggregates per-layer stats into `self.last_moe_stats`; `src/train.py` logs at eval; tests/test_moe_dispatch.py.
- **New CLI flags:** `--moe-dispatch {sorted,loop}` default `sorted`; `--expert-stats` boolean optional action default True (`--no-expert-stats` to disable).
- **Design:** flatten `N=B*T`; router gives `top_probs (N,k)`, `top_idx (N,k)`, `all_probs (N,E)`. Build assignment arrays `expert_ids = top_idx.reshape(-1)`, `token_ids = torch.arange(N, device=x.device).repeat_interleave(k)`, `gates = top_probs.reshape(-1)`. `order = torch.argsort(expert_ids, stable=True)`; `counts = torch.bincount(expert_ids, minlength=E)`; do **one host transfer per layer**: `counts_list = counts.tolist()`; cumulative offsets in Python; for each expert `e` with `c>0`: `sel = order[start:end]`; `tok = token_ids[sel]`; gather `flat[tok]`, run `experts[e](...)`, multiply by `gates[sel].unsqueeze(-1)`, `out.index_add_(0, tok, ...)`. No `.any()`, `.nonzero()`, or per-expert mask scan; `top_k>1` handled by index_add accumulation. Gradients flow through gather/index_add to expert weights and router gates. Stats per layer: `tokens_per_expert` = `counts / (N*k)` (fraction of assignments; also report per-expert unique-token fraction if desired), `router_entropy` = mean over tokens of `-(all_probs * log(all_probs+eps)).sum(-1)`, `max_load` = `counts.max() / (N*k/E)` (1.0 = perfectly balanced), `aux_loss` (existing Switch loss). Return tensors/floats; convert to CPU once at logging time, not per step.
- **Acceptance test:** old loop vs sorted dispatch identical outputs within 1e-6 and identical gradients (connect loss to out and call backward; compare expert/gate grads) for E=4, k=2, random x, including a biased router where one expert gets zero assignments; stats `tokens_per_expert` sums to 1, entropy within [0, log E], max_load >= 1, aux ~1 uniform; optional timing shows sorted faster on CPU/T4 (T4 unverified).
- **Effort:** 8 h.

### 17. Checkpoint and exact resume (item 17)

- **Files/functions:** new `src/checkpoint.py`: `save_checkpoint(path, state: dict)` (temp file + fsync + `os.replace`), `load_checkpoint(path, map_location="cpu")`, `find_latest(run_dir)`, `prune_checkpoints(run_dir, keep_last, keep_best)`; `src/train.py`: integrate `--run-dir`, `--resume`, save loop/at-end, best tracking; tests/test_resume.py.
- **New CLI flags:** `--run-dir results/runs/<name>` (default `results/runs/default`); `--resume {auto,none,<path>}` default `auto` for the Colab launcher (low-level `train_model` keeps resume off by default for unit tests); `--save-every-min 15` (0 = only at end); `--keep-last 3`; `--keep-best 1`; `--ckpt-dir <run-dir>/checkpoints` optional; `--save-at-end` default true.
- **Design:** checkpoint state dict: `format_version`, `config` (`cfg.to_dict()`), `model`, `optimizer`, `scheduler`, `scaler` (`GradScaler.state_dict()` if fp16 else None), `rng` (`torch.get_rng_state()`, `torch.cuda.get_rng_state_all()` if CUDA, `np.random.get_state()`, `random.getstate()`), `step`, `tokens_seen`, `best_val_loss`, `data_state` (`ShardedBatchLoader.state_dict()`), `total_steps`, `train_time_s`, `tokenizer_hash`, `manifest_hash`, `git_commit`, `torch_version`, `python_version`, `timestamp`. Save at optimizer-step boundaries every `--save-every-min` wall-clock minutes and at the end; write `checkpoints/step_{step}.pt` atomically and update `latest.pt` (atomic copy/symlink or a small `latest.json` pointer); prune to last K step files plus best-val file; never delete the best. Resume (`auto` finds latest valid checkpoint in run dir; checks `config`, `manifest_hash`, `tokenizer_hash`, `total_steps` compatibility, errors clearly on mismatch; restores all state before constructing the next batch/dropout call; appends logs; skips to `step+1`). On Colab, save locally then copy to Drive atomically (`*.tmp` rename) after each checkpoint (Drive FUSE latency); resume prefers Drive latest if local absent.
- **Acceptance test:** CPU fp32, dropout 0, fixed seed, tiny model, no eval between: run A 20 steps; run B 10 steps → save → new process resume → 10 steps; losses for steps 11–20 must match exactly (or within 1e-7 if nondeterministic ops; aim exact), final model state dict and `tokens_seen`/`data_state` equal; checkpoint file rotation leaves K last + best; corrupt/tmp file ignored; config/manifest mismatch raises; atomic save leaves previous valid checkpoint if interrupted. GPU fp16 exact-bitwise resume **unverified** on T4; report tolerance if nondeterministic kernels cause tiny drift.
- **Effort:** 8 h.

### 18. Append-only JSONL logging, summary JSON, metrics (item 18)

- **Files/functions:** new `src/logging_utils.py`: `class JSONLLogger(path)` with `log(record: dict)` (`json.dumps` one line, flush + `os.fsync`), `class MetricsState` accumulating `train_time_s`, `eval_time_s`, `tokens_train`; `write_summary_atomic(path, summary)`; `src/train.py` integration; `src/status.py` (reads JSONL); `src/compare.py`/`src/plot_results.py` consume summaries; tests/test_logging.py.
- **New CLI flags:** `--metrics-jsonl` default `<run-dir>/metrics.jsonl`; `--summary-json` default `<run-dir>/summary.json`; `--log-every 20` (optional train rows); `--eval-every 500`; `--eval-tokens 262144` (or `--eval-batches 64`); `--tokens-per-eval` default same; `--no-expert-stats` optional to skip stats.
- **Design — per-eval JSONL record keys:** `type: "eval"`, `step`, `tokens_seen`, `train_loss` (mean CE over train steps since last eval), `aux_loss_mean`, `val_loss`, `val_ppl` (`exp(val_loss)`), `lr`, `grad_norm` (mean over interval), `step_time_s` (mean train wall time per optimizer step since last eval, excluding eval), `tokens_per_s` (train tokens / train wall time since last eval, **excluding eval**), `eval_time_s`, `peak_memory_allocated_bytes`, `peak_memory_reserved_bytes`, `expert_stats` (per layer list/dict: `tokens_per_expert`, `router_entropy`, `max_load`, `aux_loss`; empty/dense `null`), `wall_time_s`, `timestamp`. Optional `type: "train"` rows every `--log-every` with step/train loss/lr/grad norm/tokens/s. Timing measured with explicit `time.perf_counter()` around train micro-steps only; eval timer separate; checkpoint save time excluded from train time and logged separately. Peak memory: `torch.cuda.max_memory_allocated()`/`reserved()` read at eval, reset after logging; on CPU report `0`/`null` or RSS. **Write/flush/fsync every eval** and append on resume (`"a"` mode; never rewrite), so a 12-hour run has metrics every ~500 steps. **Summary JSON** (written atomically at every eval and at end): `config`, `total_params`, `active_params`, `cache_elements_per_token_per_layer` (per variant and `kv_cache_bytes` at ctx), `corpus_hash`/`tokenizer_hash`, `manifest_hash`, `dataset`, `tokenizer`, `steps`, `tokens_seen`, `final_val_loss`, `final_val_ppl`, `elapsed_train_s`, `elapsed_eval_s`, `peak_memory_allocated_bytes`, `versions:{python, torch, cuda, gpu_name, driver, numpy, tokenizers}`, `checkpoint_path`, `status` (`running`/`complete`).
- **Acceptance test:** unit tests parse every JSONL line and assert required keys/types; appending after resume preserves earlier lines; `tokens_per_s` excludes a simulated slow `evaluate()` (monkeypatch timer; test ratio); summary has config/params/cache/hash/version fields; fsync/flush path tested by reopening file before process exit; logger writes valid JSONL with non-finite guard (loss finite).
- **Effort:** 6 h.

### 19. Colab compatibility (item 19)

- **Files/functions:** new `requirements-colab.txt`; relax `pyproject.toml` (`requires-python >=3.10`, `torch >=2.4` in main deps; keep dev pytest); `colab/install.sh` optional; notebook install cell; import smoke.
- **Target versions:** target Colab's preinstalled CUDA PyTorch (expected **Python 3.11 / PyTorch 2.4+**, **unverified**; print and record `sys.version`, `torch.__version__`, `torch.version.cuda`, `torch.cuda.get_device_name()`). Do not reinstall/upgrade torch from pip (would replace Colab's CUDA build); `requirements-colab.txt` lists only extra packages: `numpy`, `regex`, `tqdm`, `pytest`, `datasets`, `tokenizers` (or `tiktoken` per D1), `pypdf`, `python-docx`, `ebooklib`, `lxml`, `matplotlib`, `pyarrow` (datasets), and optionally `pandas` for LaTeX tables; torch line commented with "use Colab torch; require >=2.4". Code avoids >2.4-only features; `enable_gqa` attempted dynamically with fallback; no uv.
- **New CLI flags:** none (packaging).
- **Acceptance test:** fresh Colab runtime (unverified): `pip install -r requirements-colab.txt` succeeds without touching torch/CUDA, `python -c "import torch, src.LLM_arch.model"` works, `python -m src.train --help`, tiny smoke/pytest subset runs; locally verify `requirements-colab.txt` parses with pip/setuptools and no version conflict with torch 2.16 CPU in the `/tmp` venv. Document exact Colab versions in README/notebook after first run.
- **Effort:** 3 h.

---

## F. Deliverables for Colab

### 20. Notebook, launcher, status, comparison/plot (item 20)

- **Files/functions:** new `colab/run.ipynb` (cells below), `colab/sweep.py` (or `src/sweep.py`), `src/status.py` (`python -m src.status --run-dir ...`), extend `src/compare.py` with `load_summaries`, `write_markdown`, `write_latex`, `plot_loss_vs_cache_pdf` (`results/summary.md`, `results/summary.tex`, `results/loss_vs_cache.pdf`); `src/plot_results.py` optional.
- **Notebook cells / flags:**
  1. Config cell: `REPO_URL`, `DRIVE_ROOT=/content/drive/MyDrive/our_llm`, `WORK=/content/work`, `RUNS` list (`preset:variant:seed`, e.g. `gqa2_mla224:gqa:123`, `gqa2_mla224:mla:123`, `mha_ref:mha:123`, plus presets/seeds), `TOTAL_TOKENS=2_600_000_000`.
  2. Mount Drive (`google.colab.drive.mount('/content/drive')`); create dirs.
  3. Install: `pip install -q -r requirements-colab.txt` (no torch upgrade); print versions.
  4. Get repo: `git clone` or copy from Drive to `/content/repo` (do not overwrite user data); `cd` into repo; `python -m pytest -q tests -x` optional gate.
  5. Prepare data (once): if manifest incomplete/missing, run `python -m src.prepare_data --out-dir $DRIVE_ROOT/data ... --resume`; resume-safe after disconnect; skip if complete.
  6. Copy shards local: `python -m src.sharded_data copy ...` (verify sha256); prints token counts.
  7. AUTO-RESUME training launch: runs `python -m src.train --run-dir $DRIVE_ROOT/runs/<run> --resume auto --data-manifest ... --precision fp16 ...`; if run status complete skip; safe to re-run after disconnect; sweep loop over `RUNS` (`python colab/sweep.py --runs ...`) skips completed and resumes incomplete.
  8. Status cell: `python -m src.status --run-dir $DRIVE_ROOT/runs/<run>` prints latest JSONL fields, best/last val loss, tokens/s excluding eval, ETA for remaining tokens (`remaining / rolling_tokens_per_s`), last checkpoint age, GPU memory, next eval step.
  9. Inference benchmark: `python -m src.bench_infer --matching-json $DRIVE_ROOT/results/matching.json --contexts 512,1024,2048,4096,8192 --batch-sizes 1,8 --out $DRIVE_ROOT/results/infer_bench.json`.
  10. Aggregation: copy/collect summaries to `results/runs/`; `python -m src.compare --results-dir $DRIVE_ROOT/results/runs --matching $DRIVE_ROOT/results/matching.json --out-md results/summary.md --out-tex results/summary.tex --out-pdf results/loss_vs_cache.pdf`; display tables and `IPython.display.PDF/Image`; loss-vs-cache plot: x = cache elements/token/layer (or bytes at context), y = val loss, color/marker by variant, label presets/seeds; LaTeX table via `to_latex`/manual; PDF saved to Drive.
  - Drive writes: metrics JSONL appended with flush/fsync; checkpoints saved locally then copied atomically to Drive (`tmp` + rename) every N minutes; summaries copied on eval; no secrets in notebook; paths parameterized. Sweep is idempotent: skip run if `summary.json` has `status=="complete"` else resume.
- **Acceptance test:** CPU dry run with tiny synthetic data/config and `--steps 2` completes every cell (or script equivalent) and creates summary/PDF; killing the training cell and re-running resumes from latest checkpoint; status shows ETA; compare output matches manually computed loss/cache values; notebook has no hardcoded Drive username outside the config cell; PDF is valid (`%PDF` header) and LaTeX compiles or is syntactically valid.
- **Effort:** 10 h.

### 21. Time budget protocol and projection (item 21)

- **Files/functions:** new `src/bench_train.py` (`python -m src.bench_train`): `measure_step_time(model, loader, args, steps=50, warmup=20)`, `project_hours(tokens, tokens_per_s, eval_frac=0.05, restart_buffer=1.2)`, `main`; integrate ETA formula into `src/status.py`; output `results/time_budget.json`.
- **New CLI flags:** `--variants dense_gqa,moe_gqa,moe_mla`; `--context-length 512`; `--micro-batch 8`; `--grad-accum 32` (or `--global-batch-tokens 131072`); `--warmup 20`; `--steps 50`; `--precision fp16`; `--data-manifest ...`; `--matching-json ...`; `--out results/time_budget.json`.
- **Formula / protocol:** tokens per optimizer step `T_step = micro_batch * grad_accum * context_length`; measure wall time per optimizer step (fwd+bwd+optimizer+sync, no eval inside window; average over `--steps` after `--warmup`); `tokens_per_s = T_step / mean_step_time`; `steps_needed = ceil(T_total / T_step)`; `train_hours = T_total / tokens_per_s / 3600`; add eval/checkpoint/restart overhead factor (measure eval separately; `total_hours = train_hours * (1 + eval_frac) * restart_buffer`, with `eval_frac` measured as eval time per token ratio and `restart_buffer` 1.2–1.5 for Colab disconnects). Run on T4 for dense GQA, MoE GQA, MoE MLA (matched presets, all variants) at context 512, global batch 131k and optionally 262k, fp16 AMP+GradScaler, fixed seed, same data manifest; record step time, tokens/s, peak memory, GPU name/torch/CUDA versions. **No measurements taken yet (unverified).** Illustrative sensitivity only (excludes overhead; not measured):

| tokens/s | 1B tokens hours/run | 2.6B tokens hours/run |
|---:|---:|---:|
| 10,000 | 27.8 | 72.2 |
| 20,000 | 13.9 | 36.1 |
| 30,000 | 9.3 | 24.1 |

  Multiply by number of runs (e.g. 3 variants × 2 seeds = 6 runs) and overhead; report per-run and total in the paper/README. Status cell ETA uses measured rolling tokens/s excluding eval.
- **Acceptance test:** unit test on CPU tiny config verifies `project_hours` arithmetic and `tokens_per_s` from fake timings; `--bench_train` smoke on CPU with tiny model produces JSON; T4 measurement table is filled in after implementation and marked measured (not estimated) in results.
- **Effort:** 4 h.

---

## G. Tests and acceptance

### 22. New tests and existing-test updates (item 22)

- **Files/functions:** new: `tests/test_rmsnorm.py`, `tests/test_config_strict.py`, `tests/test_cache.py`, `tests/test_mla_absorbed.py`, `tests/test_presets.py`, `tests/test_param_matching.py`, `tests/test_sharded_data.py`, `tests/test_prepare_data.py`, `tests/test_resume.py`, `tests/test_logging.py`, `tests/test_moe_dispatch.py`, `tests/test_sdpa.py`, `tests/test_train_amp_accum.py`; update `tests/test_model.py` (default dropout/RMSNorm/count range/config mutation now raises), `tests/test_mla.py` (MLA pos-learned error; optional kv norm), `tests/test_moe.py`, `tests/test_train.py`, `tests/test_attention.py`, `tests/test_rope.py` (extended length).
- **New CLI flags:** none (pytest); tests should run with `pytest -q` on CPU (fp16/CUDA paths skipped when unavailable), and a small T4-tagged subset for SDPA/fp16.
- **Required test list:** cache equivalence (full vs prefill+decode fp32 all variants); measured cache bytes == `cache_values_per_token()*dtype_size*tokens*layers`; MLA absorbed == naive; RMSNorm formula/no bias; strict config errors; param matching within 0.5% and preset cache equality (incl. primary GQA n_kv=2 ↔ MLA 224); data loader determinism/state save-restore/no replacement/EOS/val disjoint; prepare_data resume idempotence on synthetic shards; resume 20 == 10+save+resume+10 identical loss; MoE sorted dispatch == old loop outputs+gradients and stats; SDPA == manual all variants with MLA V-dim fallback; gradient accumulation equivalence; logging keys/JSONL append/tokens/s excluding eval; existing 105 tests adapted.
- **Acceptance test:** all existing + new CPU tests pass via `pytest -q`; T4 smoke subset passes once hardware available; `tests/conftest.py` fixtures for tiny configs; report counts/pass-fail in `PLAN_COLAB`/README after implementation. **Current run status:** pytest not runnable in this review (missing pytest/numpy/regex/tqdm and no pip in `/tmp/tw_venv`; no uv used); real `sum(p.numel())` ran as listed above; static test count = 105 functions in 10 files — current pass/fail **unverified**.
- **Effort:** 10 h.

---

## Decisions needed from the user

| # | Decision | Options | Cost / consequences | Recommendation |
|---|---|---|---|---|
| D1 | Tokenizer for 2.6B tokens | (a) repo BPE (1256 vocab) + new fast encoder; (b) HF `tokenizers` BPE trained on FineWeb-Edu sample, vocab 4k/8k/16k/32k; (c) tiktoken GPT-2 50,257 | (a) no new dep, from-scratch story, 8–14 h coding + uncertain Python throughput (~10k–100k tok/s); (b) 3–5 h integration, fast (~0.5–5M tok/s/core), embedding params 6.3M (4k)/12.6M (8k)/25.2M (16k)/49.2M (32k) of 133.7M; (c) fastest, 2–4 h, but 77.2M (57.7%) of parameters in embed/head | **(b) HF tokenizers, vocab 8192 + EOS** (or 4096 if maximizing transformer body); run item 13 benchmark first; keep (a) only if own-BPE is a paper requirement |
| D2 | Token budget | 2.6B vs 1B primary | Per-run time scales 2.6×; illustrative 10k/20k/30k tok/s → 1B = 27.8/13.9/9.3 h, 2.6B = 72.2/36.1/24.1 h (unverified, excludes eval/restarts); multiple variants × seeds multiply | Run **1B pilot** first to verify stability/time, then **2.6B primary** for final seeds if T4 budget allows (paper asks ~2.6B); log exact token count |
| D3 | MLA geometry | (a) keep current no-q-LoRA, `nope=32`, `v=32`, rank 224; (b) add query compression `W_dq/W_uq`; (c) change rope/nope split or V dim | (a) already tested, attention 1,254,144 params, cache 256, lower V compute, naive extra up-projection; (b) more DeepSeek-V2-faithful but more params/implementation/tests and changes matched inner dims; (c) alters cache widths/comparability | **Keep (a)** as primary (plus optional `--mla-kv-norm` ablation off by default); state consequences explicitly in paper; consider (b) only as follow-up |
| D4 | Training context length | 512 vs 1024 vs 2048 (training); benchmark 512–8k | 512 fastest/lowest memory on T4, allows 131k–262k token global batch; 1024/2048 double/quadruple attention memory/time and reduce batch; longer training context benefits quality but benchmark only measures speed/memory (random tokens) | **Train at context 512**; keep long-context benchmark at 512–8k with extended RoPE tables; same ctx across variants |
| D5 | Global batch, LR, weight decay | Global batch 131k (micro 8×accum 32×512) vs 262k; peak LR 3e-4 vs 5e-4/6e-4; warmup 500 (~2.5% of 19.8k steps at 131k) vs 2%; cosine min 10%; weight decay 0.1 vs 0.01 | Larger batch fewer steps/possibly higher LR but fewer updates; 131k aligns with T4 memory (micro 8) and ~19.8k steps/2.6B; LR 3e-4 standard ~100M AdamW; wd 0.1 typical pretraining, 0.01 current repo; must be identical across variants and frozen before formal runs | **Global batch 131,072 tokens (micro 8 × accum 32 × ctx 512), AdamW peak LR 3e-4, warmup 500 steps (or 2.5% of steps, min 50), cosine to 10% of peak, betas (0.9,0.95), wd 0.1 on linear weights only, grad clip 1.0**; verify 100–200-step stability on T4 before formal runs |

---

## Risks and mitigations

| Risk | Impact | Mitigation / verification |
|---|---|---|
| T4 16 GB memory, fp16 only, no bf16/FlashAttention-2 (sm_75) | OOM at 512 context or MoE, slow attention | Micro-batch 8 default with automatic halving; keep global tokens constant by raising grad_accum; SDPA with MLA V-dim fallback; measure `max_memory_allocated` in bench/time-budget; checkpoints local, data shards local |
| Colab disconnects / 12 h sessions / Drive latency | Lost progress, corrupted files | Atomic checkpoints every 15 min (local then Drive) with exact resume; append-only JSONL on Drive; auto-resume launcher and sweep skip-complete; copy shards to local disk and verify hashes; keep last K + best |
| Throughput (Python tokenizer, MoE dispatch, eval overhead) | 2.6B tokens takes too long; budgets slip | Decide tokenizer D1 and benchmark before full prep; sorted MoE dispatch + one sync/layer; SDPA; eval on fixed 262k-token subset every 500 steps; measure steps/s with `bench_train`; 1B pilot before 2.6B |
| fp16 instabilities (overflow, NaNs, GradScaler) | Divergence / skipped steps | GradScaler with overflow detection; loss/logits/aux in fp32; skip scheduler step on overflow; grad clip after unscale; log grad norm/loss/skip count; abort/rollback on non-finite; validate on 100–200-step T4 smoke |
| SDPA MLA `E=64` vs `Ev=32` not supported on target torch/T4 | Crash or wrong results | Wrapper tests both shapes; fallback pad V to 64 + slice or manual attention; `--attn-kernel manual` switch; verify script on T4 before full runs |
| Tokenizer choice wrong / vocab-drift parameter changes | Unequal params, slow prep, weak model capacity | Matching script consumes vocab size and reruns real param counts; manifest stores tokenizer/vocab hash; vocab recommendation ≤8192; same tokenizer all variants; compare tokens vs chars in report |
| Data pipeline: HF streaming/dataset name changes, Drive quota, train/val leakage | Prep failure or invalid eval | Pin dataset config, `--limit-docs` smoke, manifest hashes/resume, doc-hash disjoint val split, validate token counts; 78 GB local disk: 2.6B uint16 ≈5.2 GB (ok); keep shards on Drive + local copy |
| Incomplete/incorrect tests or current CODE_REVIEW active counts | Wrong matching/FLOPs tables | Real active counts in §"What was verified"; update tests; matcher reports active/6×active from real model; rerun matching after RMSNorm/tokenizer; freeze `results/matching.json` |
| Numerical mismatch cache vs full / absorbed vs naive / SDPA vs manual | Invalid benchmark claims | Dedicated fp32 equivalence tests for all three variants and both MLA modes; fp16 tolerance checked separately; document tolerances in paper |
| Colab Python/torch version drift (repo requires ≥3.14/≥2.14) | Install failure / unavailable features | Relax pyproject to ≥3.10 and torch ≥2.4; `requirements-colab.txt` does not reinstall torch; notebook prints and stores versions; SDPA feature guards; **versions unverified until run** |
| Unfair comparison (non-attention differences, active params, cache mismatch) | Paper claim invalid | `assert_same_except_attention`; preset cache assertions; equal total param matching with reported residual; same tokenizer/manifest/seed/data-seed/optimizer/LR/accum/context/precision/dropout/init; log active params and FLOPs; same eval batches |
