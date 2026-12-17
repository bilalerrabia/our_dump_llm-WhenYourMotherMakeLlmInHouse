# Stage 4A report — Drive sync + Colab launcher

Branch `stage4` from `stage3`. Scope: todo part A (Drive sync) and B (Colab launcher).

## Test results

Environment: `/tmp/s4venv`, Python 3.13.14, torch 2.16.0+cpu (CPU only, no GPU).

```
python -m pytest -q tests/test_golden.py tests/test_train_stage3.py \
  tests/test_stage4_sync.py tests/test_stage4_colab.py
27 passed in 92.86s
```

New tests: `tests/test_stage4_sync.py` (6), `tests/test_stage4_colab.py` (5).
Golden logits tests (`tests/test_golden.py`) pass unchanged.

What the new tests cover (all CPU fp32):
- Delete the local run dir after a step-10 checkpoint, resume auto from `--sync-dir`: final val loss, per-step train losses and LR rows match an uninterrupted 20-step run; summary complete.
- Newer valid checkpoint wins between local and sync (local newer kept; sync restored when local is missing, including `metrics.jsonl` append position and `summary.json`).
- Interrupted sync copy (injected mid-stream error) leaves the previous valid checkpoint byte-identical, removes temp files; orphan truncated temp files are ignored by `find_latest` and pruned.
- Sync pruning keeps the 2 latest full checkpoints plus weights-only `best.pt` and respects a byte budget (oldest full dropped first; newest full + best always kept).
- After >2 checkpoint saves the sync dir holds only the last 2 full checkpoints, weights-only `best.pt` (no optimizer/state), `latest.json`, metrics.jsonl, summary.json; `sync_state.json` records step, sha256 and metrics byte offset.
- Partial eval-interval counters (`interval_state`: steps, tokens, train time, CE/aux/grad sums, nonfinite count, checkpoint time) are stored in each checkpoint; a simulated crash at a mid-interval checkpoint resumes and the first eval after resume has exactly the same `train_loss` and token counts as the uninterrupted run.
- Colab: run specs are data (`model_type:preset:variant:seed`); main runs = `moe:mha_ref:mha:123`, `moe:gqa2_mla224:gqa:123`, `moe:gqa2_mla224:mla:123`; sweep runs = presets `gqa1_mla96,gqa3_mla352,gqa6_mla736` x {gqa,mla} x seeds {123,456}. Built train commands share identical non-attention/non-matched-knob hyperparameters, data seed and token budget. Complete runs (summary status complete) are skipped; incomplete runs launch with `--resume auto`. CPU tiny end-to-end sweep passes then skips unchanged on rerun.
- `colab/run.ipynb` is valid JSON, every code cell parses, no hardcoded Drive path outside the config cell, no torch reinstall/uv.

## Implementation summary

### A. Drive sync (`src/drive_sync.py`, `src/train.py`)
- `train.py --sync-dir DIR [--sync-keep-last 2] [--sync-max-gb 3.7]` (defaults match todo: 2 full checkpoints + weights-only best, ~3.7 GB cap).
- Every checkpoint save copies the full checkpoint atomically (temp + fsync + size/sha256 verify + `os.replace`), updates the sync `latest.json`, copies logs/summary and records the metrics byte offset in `sync_state.json`; best evals write weights-only `best.pt` on the sync side; evals sync `metrics.jsonl` and `summary.json`. Sync dir is pruned to 2 latest full checkpoints + best.pt and the byte budget, deleting orphan temp files.
- Resume auto: compares valid local vs sync checkpoints by step, restores the sync copy atomically into the local run dir when newer/only available, restores `metrics.jsonl` up to the recorded append offset and `summary.json`.
- Exact resume now also stores the legacy-path data generator state (was missing for the old tensor path) and partial interval counters in checkpoints.

### B. Colab launcher (`colab/run.ipynb`, `colab/sweep.py`)
- `colab/sweep.py`: specs as data, main/sweep tables, matching.json lookup (or `match_inner_dim` fallback) for expert inner dims, builds `python -m src.train` commands with preset attention kwargs, runs/skips/resumes, writes `sweep_summary.json`; `--dry-run` available. Helpers `is_run_complete`, `main_run_specs`, `sweep_run_specs`, `build_train_command`.
- `colab/run.ipynb`: config cell (repo/branch/paths/runs/budgets), mount Drive, pip install `-q -r requirements-colab.txt` (no torch), get repo `-b`/checkout branch, prepare data once (skip if complete), copy shards locally with sha256 verification, auto-resume main sweep cell, optional short-budget sweep cell, status cell (`src.status`), inference bench cell, aggregation cell (collect synced summaries/JSONL → `src.compare` tables + figures).

## Verified only on CPU / not run
- All tests above ran on CPU fp32; no T4/CUDA/fp16 run.
- No real Google Drive mount or full-scale 2.6B-token run (tiny synthetic manifest used); Drive copy/sync is local-dir emulated.
- `colab/run.ipynb` cells were validated structurally and syntax-checked, not executed on Colab.
- Sync cost for a real ~1.6 GB checkpoint on Drive is unmeasured; cap is enforced by byte accounting and pruning only.
- Colab exact commands: run notebook cells 0-10 after setting `BRANCH`/`REPO_URL` in the config cell; CLI equivalent for a sweep:
  `python colab/sweep.py --runs "moe:mha_ref:mha:123,moe:gqa2_mla224:gqa:123,moe:gqa2_mla224:mla:123" --work-dir /content/work --drive-root /content/drive/MyDrive/our_llm --data-manifest /content/data/manifest.json --matching-json /content/drive/MyDrive/our_llm/results/matching.json --total-tokens 2600000000 --precision fp16 --device cuda`.

Open questions: sweep short-budget default (200M tokens) and sweep seeds {123,456} are assumptions; override with `--sweep-total-tokens`/`--runs` in the config cell. If `matching.json` is absent on Drive, sweep computes the matched inner dims on the Colab CPU/GPU via `match_inner_dim`.