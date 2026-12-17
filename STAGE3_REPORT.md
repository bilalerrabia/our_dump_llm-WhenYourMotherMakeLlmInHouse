# Stage 3 report

Branch: `stage3` created from `stage2`. Scope implemented: items 14, 15, 16, 17, 18 and 21 of `PLAN_COLAB.md`, plus wiring `train.py` to the Stage 2 sharded loader, golden fp32 forward regression, `scripts/t4_smoke.py`, and `scripts/lr_pilot.py`. **Not** in scope and not started: KV cache, decoding, absorbed MLA, the notebook, plots. Tag `model-freeze-candidate` is applied to the final report commit.

## Commits (stage2..stage3)

```
4a437a9 Add SDPA wrapper with fallbacks and sorted MoE dispatch with stats
7806f8a Add atomic checkpoints and append-only JSONL/summary logging helpers
d8aeeb1 Wire train.py to sharded loader with AMP accumulation, resume and logging
ef29ee3 Add status/bench_train, golden forward regression, T4 smoke and LR pilot scripts
2af793a Document Stage 3 harness and fix OOM retry state handling
```

## 1. Test results

Environment: `/tmp/tw_venv`, Python 3.14.4, torch 2.16.0+cpu, NumPy 2.5.5, tokenizers 0.23.3, datasets 5.2.0, pytest 9.2.0. CPU only, no GPU.

Baseline before Stage 3: `155 passed in 19.86s` (Stage 2).

Final full run:

```
/tmp/tw_venv/bin/python -m pytest -q
```

Result: **`202 passed in 37.03s`** (no failures, no skips). 47 new test functions: `tests/test_sdpa.py` (6), `tests/test_moe_dispatch.py` (7), `tests/test_checkpoint_logging.py` (8), `tests/test_train_stage3.py` (13), `tests/test_status_bench.py` (7), `tests/test_golden.py` (3), `tests/test_scripts_stage3.py` (3).

What the new tests exercise (all on CPU, fp32 unless noted):
- SDPA vs manual fp32 logits for MHA, GQA and MLA; GQA `enable_gqa=True` called with `n_kv` heads and no repeat; repeated-K/V fallback; MLA pad-V/slice fallback; backend names; eval dropout disabled.
- MoE sorted dispatch == old loop outputs and gradients (including zero-token experts) and aux loss; stats (`tokens_per_expert` sums to 1, entropy in `[0, log E]`, `max_load >= 1`, aux ~1 uniform); JSON conversion; `collect_stats=False`.
- Checkpoint atomic save/load/no leftover temps; failed save preserves previous valid file; `find_latest` pointer/corrupt fallback ignoring tmp files; `prune_checkpoints` keeps last K + best; JSONL valid lines, non-finite guard (raises on NaN/Inf), reopen visibility, fsync call, append vs truncate; `MetricsState` tokens/s excludes eval time; atomic summary.
- Training: gradient accumulation equals combined batch grads; `tokens_seen` per optimizer step (`micro_batch * grad_accum * ctx`); LR lambda warmup/cosine/min-frac formula; `derive_grad_accum`; `halve_batch_shape`; forced-overflow scaler skips scheduler step and leaves weights unchanged; CLI defaults; sharded loader wiring -> JSONL eval/train records + summary + checkpoints; `tokens_per_s` excludes a slowed eval; MoE expert stats in eval record; old tiny-corpus API/CLI path still works.
- **Exact resume in a new process:** 20 uninterrupted steps == 10 steps + save + fresh process `resume=auto` + 10 steps; all 20 per-step train losses and grad norms match (test tolerance 1e-9), final val loss matches, and final model weights are `torch.equal`. Uses the sharded loader and checkpoint state.
- Golden fp32 forward logits for dense/MoE MHA/GQA/MLA in `tests/golden/` plus weights; matches with atol 1e-5/rtol 1e-4; MoE reference-loop dispatch also matches goldens.
- `bench_train` projection arithmetic, tiny CPU step timing, CLI CPU JSON smoke; `status` ETA/rolling tokens/s/status formatting/override; `t4_smoke` CPU tiny two-variant 2-step run with resume cycle; `lr_pilot` CPU tiny three-LR runs + skip-complete rerun.

## 2. What was verified only on CPU (and what was not run)

- **Everything above ran on CPU fp32 only.** No GPU is present; no T4 fp16/AMP run, no CUDA GradScaler overflow, no CUDA peak memory, and no CUDA OOM fallback was actually triggered. The GradScaler overflow scheduler-skip logic was tested with a fake scaler; `halve_batch_shape` is unit-tested, and the OOM catch/rewind path is implemented but **unverified on CUDA**.
- SDPA was tested against the manual reference on CPU torch 2.16. The user-supplied facts (Colab Python 3.13 / torch 2.14.1+cu130, T4 23.6 fp16 TFLOPs, SDPA supports QK 64/V 32 MLA and `enable_gqa=True` GQA) were **not re-measured here**.
- `scripts/t4_smoke.py` was run only in its CPU tiny mode (`--device cpu --precision fp32`), not the real 30 fp16 steps at vocab 8192 / context 512; `scripts/lr_pilot.py` was run only on a tiny synthetic manifest/tiny model, not the 100M-token three-LR pilot.
- Golden logits/weights were generated on torch 2.16.0+cpu; cross-version numerics on Colab torch 2.14 were not verified.
- Full training with `--data-manifest` at real scale was not run; only tiny synthetic manifests (CPU) and CLI path tests.
- `--compile` (torch.compile) flag is wired/recorded but not executed/tested here.
- Job 5 requirement "exact resume new process" is verified on CPU; fp16/CUDA bitwise resume tolerance on T4 is unverified (as planned in item 17).
- `--no-expert-stats` is wired to config/collect_stats (MoE unit test covers `collect_stats=False`), but a full train JSONL run with `--no-expert-stats` was not separately tested.

## 3. Implementation summary by item

### Item 1 — train.py wired to Stage 2 loader
- `--data-manifest`, `--micro-batch`/`--batch-size`, `--grad-accum`, `--global-batch-tokens`, `--total-tokens`, `--data-seed`, `--verify-shards/--no-verify-shards`, `--eval-every`, `--eval-every-tokens`, `--eval-batches`, `--eval-tokens`.
- With `--data-manifest`, manifest is hash/size-validated, `ShardedBatchLoader` supplies deterministic train steps and fixed val batches; steps derived as `ceil(total_tokens / (micro_batch*grad_accum*ctx))` unless `--steps` overrides. Without it, the old corpus/tokenizer in-memory path and `train_model` API remain working.
- `derive_grad_accum` requires exact divisibility of global batch tokens; OOM fallback keeps `micro_batch*grad_accum` constant via `ShardedBatchLoader.set_micro_batch`.

### Item 2 — AMP, accumulation, scheduler, OOM
- `--precision fp32|fp16`; fp16 requires CUDA (`--device cuda`), uses fp32 master weights, `torch.autocast("cuda", fp16)`, fp32 CE loss from `logits.float()`, fp32 aux loss, `GradScaler`.
- Per micro-batch loss `/grad_accum` backward; after accumulation: `unscale_`, `clip_grad_norm_`, `scaler.step`, `scaler.update`, scheduler advanced only when scale did not drop (overflow counted/logged). Grad clip after unscale.
- CLI paper defaults: ctx 512, micro-batch 8, grad-accum 32 (global 131072 tokens = 8×32×512), lr 3e-4, `--lr-min-frac 0.1`, `--warmup-steps` auto = max(1, round(0.025*steps)), betas (0.9, 0.95), wd 0.1, clip 1.0, eval-every 500, eval-batches 64. `--total-tokens` default 0 (unset; `--steps` then defaults to 200). `--precision` CLI default fp16; CPU runs pass `--precision fp32`.
- OOM: catches CUDA OOM during micro-batch forward/backward, empties cache, zeroes grads, halves micro-batch / raises grad-accum (`halve_batch_shape`), rewinds loader (or old generator) to the pre-step state so no windows are skipped, logs an `oom` JSONL event, records in metrics/summary `oom_events`, and retries the same step. If micro-batch is 1 it re-raises.

### Item 3 — SDPA wrapper
- `src/LLM_arch/sdpa.py`: `sdpa_attention(q,k,v,is_causal,dropout_p=0.0,enable_gqa=False,kernel="sdpa")`, records `LAST_BACKEND`; `kernel="manual"` is the reference (softmax/mask/dropout).
- GQA: native `enable_gqa=True` with `n_kv` heads (no repeat materialization); only on failure repeats K/V inside adapter (`sdpa_gqa_repeat_fallback`). MLA: native call first; only if it fails, pads V to QK dim, calls SDPA, slices V head dim (`sdpa_pad_v_fallback`). Final fallback is manual.
- Attention/MLA modules have `last_backend`; `GPTModel.last_attn_backends` logs per layer; eval JSONL/summary/metrics record unique backends. Config field `attn_kernel`; CLI `--attn-kernel {sdpa,manual}` default sdpa.

### Item 4 — MoE sorted dispatch + stats
- `MoE.forward` defaults to `dispatch_sorted` (`torch.argsort(..., stable=True)` + one `torch.bincount(...).tolist()` host sync per layer; per-expert gather/index_add), old nested loop kept as `forward_loop_reference`/`--moe-dispatch loop`.
- `compute_router_stats`: `tokens_per_expert` fractions, `router_entropy` mean over tokens, `max_load` relative to uniform expectation (1.0 balanced), plus `aux_loss`; stats remain tensors through training and are converted once at eval logging (`stats_to_json`). `MoE.last_stats`, `GPTModel.last_moe_stats` per layer; `--expert-stats/--no-expert-stats`.

### Item 5 — Checkpoints and exact resume
- `src/checkpoint.py`: `save_checkpoint` (temp file + fsync + os.replace + dir fsync), `load_checkpoint(weights_only=False)`, `find_latest` (valid `latest.json` pointer then descending step scan, skips tmp/corrupt), `prune_checkpoints(run_dir, keep_last, keep_best)` never deleting `best.pt` if kept, `update_latest`.
- `train_model` state: `format_version`, `config`, `model`, `optimizer`, `scheduler`, `scaler`, `rng` (torch CPU, CUDA states if available, NumPy, Python random), `step`, `tokens_seen`, `best_val_loss`, `data_state` (loader state_dict), `total_steps`, `train_time_s`, `eval_time_s`, `tokens_train`, curves/last-eval counters, `overflow_count`, `oom_events`, hashes/dataset/tokenizer, `git_commit`, `torch_version`, `python_version`, `timestamp`.
- CLI: `--run-dir`, `--resume {auto,none,path}` default auto, `--save-every-min` (default 15), `--keep-last 3`, `--keep-best 1`, `--ckpt-dir`, `--save-at-end`; resume validates config, manifest/tokenizer hashes and total_steps, restores all state before the next batch, appends logs, skips to `step+1`. Best val checkpoint saved on improvement.
- Exact-resume test in new process passes with matching per-step losses/grad norms and identical final weights.

### Item 6 — Logging
- `src/logging_utils.py`: `JSONLLogger` appends one JSON line per record with flush + `os.fsync` per write (append mode on resume; `allow_nan=False` non-finite guard), `MetricsState` accumulates train/eval time and tokens, `write_summary_atomic`.
- Eval JSONL record keys: `type="eval"`, `step`, `tokens_seen`, `train_loss` (interval mean CE), `aux_loss_mean`, `val_loss`, `val_ppl`, `lr`, `grad_norm`, `step_time_s`, `tokens_per_s` (train tokens/train wall time excluding eval), `eval_time_s`, `peak_memory_allocated_bytes`, `peak_memory_reserved_bytes` (0/0 on CPU), `expert_stats` (per-layer list or null), `attn_backends`, `overflow_count`, `checkpoint_time_s`, `wall_time_s`, `timestamp`. Optional `type="train"` rows every `--log-every`: `step`, `train_loss`, `aux_loss`, `lr`, `grad_norm`, `tokens_seen`, `tokens_per_s`, `timestamp`. Non-finite grad norms log as null (overflow still counted).
- Atomic `summary.json` includes `config`, `total_params`, `active_params`, `cache_elements_per_token_per_layer`, `kv_cache_bytes_at_context`, `tokenizer_hash`, `manifest_hash`, `dataset`, `tokenizer`, `steps`, `total_steps_scheduled`, `planned_tokens`, `eval_every`, `tokens_seen`, `final_val_loss`, `final_val_ppl`, `elapsed_train_s`, `elapsed_eval_s`, peak memory, `versions` (python/torch/cuda/gpu_name/numpy/tokenizers/driver), `git_commit`, `checkpoint_path`, `status`, precision/micro/accum/overflow/oom/backends. Written at each eval and end.

### Item 7 — bench_train + status
- `src/bench_train.py`: `measure_step_time(model, loader, args, steps=50, warmup=20)` times fp32/fp16 optimizer steps (fwd+bwd+clip+step, CUDA sync, no eval), records step time, tokens/s, tokens/step, peak memory, device/GPU/torch/cuda; `project_hours(tokens, tokens_per_s, eval_frac=0.05, restart_buffer=1.2)`; `--variants` default `dense_gqa,moe_gqa,moe_mla`, context 512, micro 8, grad-accum/global 131072, matching-json/resolve inner dims, data-manifest or synthetic random-token fallback, `--out results/time_budget.json` with projections for 1.3B and 2.6B tokens.
- `src/status.py`: `compute_eta`, `rolling_tokens_per_s` (weighted over last N eval intervals using eval-excluded tokens/s), `build_status` and CLI printing latest eval fields, best/last val loss, rolling tokens/s, ETA from remaining/rolling, last checkpoint path/age/step, peak GPU memory, next eval step, `--json` option.

### Item 8 — Golden regression
- `tests/golden/`: `input.npy`, `configs.json` (fixed model seed 20260101, input seed 99), for `dense_mha`, `dense_gqa`, `dense_mla`, `moe_mha`, `moe_gqa`, `moe_mla`: `<name>.npy` fp32 logits shape `(2,8,64)` and `<name>_weights.npz` state dict; regenerated by `scripts/make_golden.py` only on intentional forward changes. `tests/test_golden.py` loads weights, checks forward logits vs goldens and loop-dispatch MoE vs goldens.

### Item 9 — scripts/t4_smoke.py
- Runs GQA-MoE and MLA-MoE at real defaults (vocab 8192/context 512, matched MoE inner dims via `match_inner_dim` or flags, primary preset n_kv=2 / kv rank 224 / rope 32) for 30 steps as 15 steps -> checkpoint -> resume auto for the remaining 15 (one resume cycle), using prepared manifest or auto-generated synthetic 8192-vocab shard. Prints per variant: final val loss, last train loss, grad norm, tokens/s, peak memory allocated/reserved, SDPA backend list, overflow count/flag, resume_ok; writes `t4_smoke_results.json`.
- CPU tiny dry-run tested; real Colab T4 command below.

### Item 10 — scripts/lr_pilot.py
- Three complete mini-runs (default 100M tokens each, steps derived, full warmup+cosine schedule via `train_model`) for peak LR `{3e-4, 6e-4, 1e-3}` on MoE-GQA primary config (`gqa2_mla224`, matched inner dim), using `--data-manifest`; checkpoints/resume auto per LR, skips already-complete runs on rerun; writes one JSONL per LR (`<out-dir>/lr_<lr>.jsonl`) plus `lr_pilot_summary.json`.

## 4. Changed behaviour / defaults

| Area | Before (Stage 2) | Stage 3 |
|---|---|---|
| CLI context/micro/accum | ctx 128, batch 8, no accum | ctx 512, `--micro-batch` 8 (alias `--batch-size`), `--grad-accum` 32, `--global-batch-tokens` 131072, `--total-tokens` 0/unset |
| CLI precision | none (fp32) | `--precision fp16` default (requires CUDA; CPU pass `--precision fp32`), fp32 master weights, GradScaler, overflow count |
| LR schedule | 200-step warmup/5 + cosine to 0 | warmup default max(1,round(0.025*steps)) or `--warmup-steps`, cosine to `lr * --lr-min-frac` (0.1) not zero |
| Eval defaults | eval-every 50, eval-batches 10 | eval-every 500, eval-batches 64, optional eval-tokens/eval-every-tokens |
| Attention kernel | manual only | `--attn-kernel sdpa` default with manual reference; config `attn_kernel`, model logs backends |
| MoE dispatch/stats | nested loop only | `--moe-dispatch sorted` default (loop reference), `--expert-stats` on default, config fields `moe_dispatch`, `expert_stats`, per-layer stats in eval JSONL |
| Run dirs/checkpoints | `--ckpt` single legacy file | `--run-dir results/runs/default`, auto-resume, atomic step checkpoints + `latest.json` + `best.pt`, rotation, `--save-every-min 15` |
| Logging | single metrics JSON at end | append-only fsynced `metrics.jsonl`, atomic `summary.json`, per-eval/per-train records, ETA status |
| Config shape | attn/gqa/mla fields | adds `attn_kernel`, `moe_dispatch`, `expert_stats` (checkpoints/config json include them) |
| Test count | 155 | 202 passed |
| Docs/Makefile | Stage 2 | README/AGENT updated; `make train` passes explicit CPU-safe flags |

## 5. Exact Colab T4 commands

Assumes the repo is at `/content/repo` on branch `stage3` (or a copy of it), requirements installed (`pip install -q -r requirements-colab.txt`; do not reinstall torch), and Stage 2 shards copied/verified at `/content/data/manifest.json` (see `colab/prepare_data_cells.md`).

```bash
# 0) Setup
%cd /content/repo
git fetch --all || true
git checkout stage3 || true
pip install -q -r requirements-colab.txt
python - <<'PY'
import torch, sys
print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY

# 1) T4 smoke: GQA-MoE + MLA-MoE real config, 30 fp16 steps each with one resume cycle
python scripts/t4_smoke.py \
  --data-manifest /content/data/manifest.json \
  --device cuda --precision fp16 \
  --out-dir /content/drive/MyDrive/our_llm/t4_smoke
# (optional: omit --data-manifest to auto-generate a synthetic 8192-vocab shard)

# 2) Training step-time benchmark + wall-clock projections
python -m src.bench_train \
  --data-manifest /content/data/manifest.json \
  --variants dense_gqa,moe_gqa,moe_mla \
  --context-length 512 --micro-batch 8 --grad-accum 32 --global-batch-tokens 131072 \
  --warmup 20 --steps 50 --precision fp16 --device cuda \
  --out /content/drive/MyDrive/our_llm/time_budget.json
# (omit --data-manifest for synthetic random-token timing)

# 3) LR pilot: 3 complete 100M-token mini-runs, cosine included, resumable; one JSONL per LR
python scripts/lr_pilot.py \
  --data-manifest /content/data/manifest.json \
  --out-dir /content/drive/MyDrive/our_llm/lr_pilot \
  --total-tokens 100000000 \
  --lrs 0.0003,0.0006,0.001 \
  --device cuda --precision fp16 \
  --save-every-min 15
# Rerun the same command after any disconnect; completed LRs are skipped and partial ones resume.

# 4) Status / ETA for a run
python -m src.status --run-dir /content/drive/MyDrive/our_llm/lr_pilot/run_lr_0.0003
```

Notes for T4 commands:
- `t4_smoke.py` default inner dims are resolved with `match_inner_dim` for the MoE primary preset at vocab 8192 unless `--expert-inner-dim-gqa/--expert-inner-dim-mla` are passed; `--n-kv-heads 2`, `--kv-lora-rank 224`, `--qk-rope-head-dim 32`, 4 experts top-2, steps 30 split 15+15 (save + resume).
- `lr_pilot.py` creates `run_lr_<lr>/` (checkpoints/summary) and `lr_<lr>.jsonl` under `--out-dir`; requires a prepared manifest.
- On T4, fp16 requires `--device cuda`; if OOM occurs during a micro-batch the trainer halves micro-batch, doubles grad-accum, logs an `oom` JSONL event and retries the step.

## 6. Open questions / not done

1. **T4 measurements pending:** no actual T4 fp16 step time, peak memory, overflow rate, OOM fallback, or `t4_smoke`/`lr_pilot` real-scale result was measured here. The T4 commands above are the required verification.
2. **fp16 exact-resume:** CPU fp32 resume is bit-identical in the test; GPU fp16 kernels may introduce small drift, so report the actual tolerance from the first T4 `t4_smoke` resume cycle.
3. **Golden cross-torch tolerance:** goldens were generated on torch 2.16 CPU; confirm the 1e-5/1e-4 tolerance holds on Colab torch 2.14 (regenerate only on intentional forward changes).
4. **Checkpoint cost on T4:** full fp32 master optimizer+model checkpoint for ~134M params is ~2 GB; saving every 15 min to local then copying to Drive (not implemented here—Stage 3 only saves locally under run-dir) may need the Drive copy wrapper in the notebook stage.
5. **`--compile`** is wired but not tested; leave off until a T4 smoke passes.
6. **OOM path logging/summary** is implemented and helper-tested, but a real OOM event was not triggered; verify `oom_events` and data rewind on T4.
7. **MoE sorted dispatch sync count** is by construction one `counts.tolist()` per layer; a GPU-side sync-count profiler check is unverified.
8. **Resume interval accounting:** checkpoint saves model/optimizer/scheduler/scaler/RNG/data state and step/tokens, but not partially accumulated per-eval interval counters; loss itself is exact, while `train_loss`/`tokens_per_s` in the first eval after a mid-interval resume cover only post-resume steps.
9. **`lr_pilot` schedule/targets:** uses the same fixed other hyperparameters as paper defaults; if D5 changes peak LR choices or total tokens, pass flags accordingly.
10. Scope exclusions confirmed untouched: no KV cache/decoding/absorbed MLA, no notebook, no plots; no changes to `STAGE1_REPORT.md`/`STAGE2_REPORT.md`; `todo.txt` left uncommitted as the task file.