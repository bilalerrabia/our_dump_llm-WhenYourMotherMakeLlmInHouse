# Stage 5 report

Small patch on branch `stage5` from `stage4`. Scope: todo items 1-4 (sweep
pass-through/options/order, cleanup script, drive bytes print, tests). Training
forward untouched: `tests/golden/` passes unchanged.

## Test results

Environment: `/tmp/s4venv`, Python 3.13.14, torch 2.16.0+cpu (CPU only, no GPU).

```
python -m pytest -q
244 passed in 82.25s (0:01:22)
```

Stage 4 baseline was 234 passed. Stage 5 adds `tests/test_stage5.py` with 10
test functions (one parametrized over 3 non-complete statuses): flag
pass-through, sweep preset/seed subsets, run ordering (variant names and exact
run names), drive bytes output/payload, cleanup dry-run, cleanup delete, root
and nested step files, refusal for running/failed/None/missing summaries, CLI
exit code and kept files.

Coverage of the new pieces (CPU temp dirs unless noted):
- `colab/sweep.py` passes `--lr`, `--lr-min-frac`, `--warmup-steps`,
  `--sync-keep-last`, `--sync-max-gb` into `src.train`; when `--warmup-steps`
  is omitted the flag is not sent (train derives the default).
- `--sweep-presets` accepts comma- or space-separated subsets of
  `gqa1_mla96, gqa3_mla352, gqa6_mla736` (default all); invalid presets raise
  `ValueError`. `--sweep-seeds` controls the sweep seed list; `--include-sweep`
  plan has 3 main + `len(presets)*2*len(seeds)` sweep runs with the 200M budget.
- `--run-order` accepts variant names (`mla,gqa,mha`) or exact run names; it
  validates missing/duplicate/unknown tokens, keeps seeds stable within a
  variant, and `sweep --dry-run` returns/persists entries in that order; runs
  still execute sequentially (one `subprocess.run` at a time).
- End of sweep prints `[drive] <run>: <bytes> bytes (<GiB>) in <dir>` for every
  run plus `[drive] total: ...`, stores `drive_bytes` per run and
  `drive_bytes.total_bytes` in `sweep_summary.json`; existing completed sync
  directories are measured even when skipped.
- `scripts/cleanup_run.py --drive-run-dir DIR [--dry-run]`: refuses missing/
  unreadable summary or status != `complete` (prints `[refused] ...` to stderr,
  exit code 1 for CLI); dry-run prints each `checkpoints/step_*.pt` that would
  be deleted plus total bytes freed and deletes nothing; real cleanup deletes
  only `step_*.pt` (nested `checkpoints/` and root-level), keeps `best.pt`,
  `summary.json`, `metrics.jsonl`, `latest.json` (and `sync_state.json`),
  reports deleted files and freed bytes. Actual tiny sweep run path is also
  exercised by the existing Stage 4 tiny CPU sweep test in the full suite.

## Changes

### 1. `colab/sweep.py`
- New CLI flags: `--warmup-steps` (default None), `--sync-keep-last` (default
  2), `--sweep-presets`, `--run-order`; existing `--lr`, `--lr-min-frac`,
  `--sweep-seeds`, `--sync-max-gb` wired through the config dict.
- `build_train_command` now emits `--sync-keep-last` from config (was hardcoded
  `2`) and `--warmup-steps` only when set.
- `validate_sweep_presets("...")` + `build_run_plan(..., sweep_presets=...)`
  restrict the short-budget sweep to the requested subset; payload records
  `sweep_presets`, `sweep_seeds`, `run_order`.
- `apply_run_order(plan, run_order)` reorders the plan (variant grouping or
  explicit run names) before launching; subprocesses remain sequential.
- `src/drive_sync.directory_bytes(path)` helper added; sweep prints per-run and
  total Drive bytes at the end and includes them in `sweep_summary.json`.
- Docstring updated for `--sweep-seeds`, `--sweep-presets`, `--run-order`.

### 2. `scripts/cleanup_run.py`
- `CleanupRefused(ValueError)`, `cleanup_run(drive_run_dir, dry_run=False)`,
  `find_step_checkpoints(run_dir)`, `parse_args`, `main`.
- Checks `DIR/summary.json` exists, parses as a dict, and `status == "complete"`
  before touching any file. Deletes only `step_*.pt` recursively under the run
  dir; keeps best/summary/metrics/latest and other metadata.
- `--dry-run` prints `[dry-run] would delete <rel> (<bytes> bytes)` plus total
  bytes freed; real run prints `[delete]` lines and `[cleanup] deleted N
  file(s), freed X bytes; kept ...`.

### 3. Tests (`tests/test_stage5.py`)
- 10 tests covering the above; full suite 244 passed, golden tests unchanged.

## Exact Colab commands

Run from `/content/repo` on branch `stage5` (setup/install as in
`colab/run.ipynb`; no torch reinstall):

```bash
git fetch --all --tags && git checkout stage5 && git pull --ff-only origin stage5 || true
pip install -q -r requirements-colab.txt
python -m pytest -q tests/test_golden.py tests/test_stage5.py -x

# Main runs in a stated order (mla, then gqa, then mha), explicit LR/warmup/sync
# flags passed through to src.train; auto-resume and skip-complete unchanged.
python colab/sweep.py \
  --runs "moe:mha_ref:mha:123,moe:gqa2_mla224:gqa:123,moe:gqa2_mla224:mla:123" \
  --run-order mla,gqa,mha \
  --lr 3e-4 --lr-min-frac 0.1 --warmup-steps 500 \
  --sync-keep-last 2 --sync-max-gb 3.7 \
  --work-dir /content/work \
  --drive-root /content/drive/MyDrive/our_llm \
  --data-manifest /content/data/manifest.json \
  --matching-json /content/drive/MyDrive/our_llm/results/matching.json \
  --total-tokens 2600000000 --precision fp16 --device cuda

# Optional short-budget subset: only two presets and two seeds (space or comma
# list for --sweep-presets), runs main + subset sequentially in one command.
python colab/sweep.py --include-sweep \
  --seeds 123 \
  --sweep-presets gqa1_mla96,gqa3_mla352 \
  --sweep-seeds 123 456 \
  --run-order gqa,mla,mha \
  --work-dir /content/work \
  --drive-root /content/drive/MyDrive/our_llm \
  --data-manifest /content/data/manifest.json \
  --matching-json /content/drive/MyDrive/our_llm/results/matching.json \
  --total-tokens 2600000000 --sweep-total-tokens 200000000 \
  --precision fp16 --device cuda

# Sweep prints drive bytes per run and total at the end, e.g.
#   [drive] moe_mla_gqa2_mla224_s123: 4012345678 bytes (3.737 GiB) in ...
#   [drive] total: 12000000000 bytes (11.176 GiB)

# Inspect/cleanup a completed Drive run's full step checkpoints (dry-run first)
python scripts/cleanup_run.py \
  --drive-run-dir /content/drive/MyDrive/our_llm/runs/moe_mla_gqa2_mla224_s123 \
  --dry-run
python scripts/cleanup_run.py \
  --drive-run-dir /content/drive/MyDrive/our_llm/runs/moe_mla_gqa2_mla224_s123

# Dry-run all runs (incomplete/failed runs are refused by cleanup_run)
for d in /content/drive/MyDrive/our_llm/runs/*/; do
  echo "== $d"
  python scripts/cleanup_run.py --drive-run-dir "$d" --dry-run || true
done
```

`scripts/cleanup_run.py` keeps `best.pt`, `summary.json`, `metrics.jsonl` and
`latest.json`, so the run summary/table and weights-only best remain on Drive;
only full `step_*.pt` files are removed (about 1.6 GB each, 2 kept per run by
default -> ~3.2 GB freed per completed run).

## Verified only on CPU / not run

- All tests and the tiny sweep dry-run/cleanup ran on CPU with temp/local
  directories; no T4/CUDA run and no real Google Drive mount or deletion of a
  real 1.6 GB checkpoint. Real Drive deletion time/atomicity is untested.
- The training forward was not modified; golden tests pass unchanged.

## Open questions

1. `cleanup_run.py` keeps `latest.json` per requirement; after removing step
   files it points at a deleted checkpoint. Completed runs are skipped by sweep
   via `summary.json`, so this is harmless for sweeps, but manual `--resume auto`
   on such a folder would find no checkpoint (summary still says complete).
2. `--sweep-seeds` uses space-separated integers (`--sweep-seeds 123 456`);
   `--sweep-presets` accepts both comma and space lists.
3. `--run-order` with variant names groups all seeds of a variant together
   (`gqa123, gqa456, ...`); use exact run names if you want seed-interleaved
   order.
4. `colab/run.ipynb` remains on its Stage 4 cells (new flags are available via
   the CLI commands above; notebook config does not expose them yet).
5. Drive bytes printed are the recursive size of the sync folder; for full
   runs expect ~3.7 GiB per run after 2-full+best pruning, ~1.6+0.5 GiB after
   cleanup.