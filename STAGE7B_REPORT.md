# Stage 7B report

Scope: usability pass — progress/log readability, a single-run Colab launcher,
extended status output, checkpoint cadence defaults with immediate Drive sync,
and Colab notebook updates. Model forward and golden tests were not changed
(`git diff --stat -- tests/golden src/LLM_arch` is empty).

## 1. Progress bar and plain log lines (`src/train.py`)

- Added `_format_eta` (`hh:mm:ss`, `--:--:--` when unknown).
- tqdm postfix now carries, in addition to `ce/aux/lr/gn`:
  `tokens=<tokens_seen>/<planned_total_tokens>`, `tok/s=<session tokens/s>`,
  `ETA=<hh:mm:ss>`. ETA is `remaining_tokens / session_tok_s` where
  `remaining = total_steps_scheduled * micro_batch * grad_accum *
  context_length - tokens_seen`; session tokens/time count training work only.
- Every `--log-every` steps (default changed to 25 in `train_model`, the
  `src.train` CLI, `colab/sweep.py` and `scripts/lr_pilot.py`) and on the final
  step of the run, one plain single-line record is printed with `flush=True`,
  no carriage returns:
  `[train] step 2/4 | loss 4.1710 | lr 5.50e-04 | tok/s 287.7 | ETA 00:00:00 | tokens 32/64`
  (fields: step, loss, lr, tok/s, ETA, tokens seen/total).
- tqdm continues to use stderr with `\r`; stdout log lines stay grep-friendly.
- Existing JSONL train/eval rows and summary fields are unchanged.

## 2. Single-run Colab launcher (`colab/launch.py`)

New CLI plus importable helpers:

- `parse_args` / `build_train_command`: accepts `--run-name NAME` with
  `--work-dir` (default `/content/work`) and `--drive-root` (default
  `/content/drive/MyDrive/our_llm`), or explicit `--run-dir`/`--sync-dir`;
  defaults log path to `<sync-dir>/train.log`. Unrecognised arguments are
  passed through to `python -m src.train`. `--resume auto` is always added;
  forwarded `--resume auto` is accepted, other resume modes are rejected so a
  re-run cannot accidentally restart. `--dry-run` prints paths/command/latest
  checkpoint without executing or creating a log.
- `find_latest_sync_checkpoint(sync_dir)`: uses `checkpoint.find_latest` on the
  Drive sync dir (valid `latest.json` pointer then descending valid step scan),
  returns `None` when no valid checkpoint exists.
- `run`:
  - logs discovered Drive checkpoint (with step) or "starting fresh";
  - runs `[sys.executable, "-u", "-m", "src.train", "--run-dir", ...,
    "--sync-dir", ..., "--resume", "auto", ...]` in the foreground, with
    `PYTHONUNBUFFERED=1`, `cwd` at repo root;
  - streams child stdout/stderr (merged, binary chunks, including tqdm `\r`
    updates) to the terminal immediately and appends the same bytes to
    `<sync-dir>/train.log`, flushing each chunk plus a launch header/footer;
  - forwards Ctrl-C to the child and waits for it to flush/save;
  - re-running the same command passes `--resume auto` with the same
    `--sync-dir`, so `train_model` restores the newer local/Drive checkpoint
    (including metrics/summary when local is empty) and continues; when both
    are absent it starts fresh.
- `main` returns a result dict and the `__main__` wrapper exits with the child
  return code.

## 3. `src.status` output (`python -m src.status --run-dir ...`)

- `build_status` adds:
  - `percent_done` = `100 * tokens_seen / total_tokens` (clamped 0..100,
    rounded 2dp; `None` when no total is known),
  - `last_checkpoint["time"]` (UTC ISO timestamp of checkpoint file mtime) and
    `last_checkpoint["mtime"]` (epoch seconds), alongside existing `path`,
    `step`, `age_s`.
- `format_status` now prints:
  - `status: ... | step: ... | percent done: XX.XX%`
  - `tokens seen: 300 / 1,000`
  - `best val loss: ... | last val loss: ...`
  - existing rolling tokens/s and `ETA: hh:mm:ss (remaining ... tokens)`
  - `last checkpoint time: 2023-11-14T22:13:20+00:00 | path: ... (step ..., age ...s)`
  - existing peak memory and next eval step lines.
- `--json` exposes the new `percent_done` and checkpoint time fields too.

## 4. Checkpoint cadence defaults and immediate Drive sync

- CLI defaults changed: `--save-every-min 20.0` (was 15), `--keep-last 2`
  (was 3) in `src/train.py`; `colab/sweep.py` defaults now
  `--save-every-min 20.0`, `--log-every 25`, `--sync-keep-last 2`;
  `scripts/lr_pilot.py` matches (`--log-every 25`, `--save-every-min 20.0`,
  `--keep-last 2`). `train_model` low-level defaults remain
  `save_every_min=0.0` / `keep_last=3` for unit tests.
- Sync behavior audited: `save_run_checkpoint` already calls
  `drive_sync.sync_checkpoint_to_drive` + `sync_logs` + `prune_sync_dir`
  immediately after every local periodic/end checkpoint save, and
  `sync_weights_best_to_drive` immediately on every new best eval checkpoint.
  No deferred/batched sync exists. Added a test that `save_every_min=1e-9`
  produces `step_1.pt`, `step_2.pt`, `step_3.pt` in the Drive sync dir while
  local rotation keeps only the last 2 (`step_2.pt`, `step_3.pt`).

## 5. Colab notebook (`colab/run.ipynb`)

- Replaced the separate mount/install/get-repo cells with one idempotent
  **Setup** cell: mounts Drive only when `DRIVE_ROOT` is missing, creates
  directories, clones only if `REPO_DIR/.git` is missing, then fetch/checkout/
  pull branch, and installs `requirements-colab.txt` without touching torch.
  Existing cells are safe to re-run.
- Added an optional **single-run launch** markdown + code cell showing
  `colab/launch.py` usage (`LAUNCH_SINGLE_RUN = None` by default, so Run All
  does not duplicate the sweep).
- Replaced the status cell with a **Monitor** cell that runs
  `python -m src.status --run-dir ...` for every local run (falls back to
  Drive runs) and prints percent done, tokens seen, ETA, last checkpoint time
  and last val loss.
- Existing notebook structure/needle test still passes (config cell remains
  the only place with the hardcoded Drive root, all code cells parse).

## 6. Tests (`tests/test_stage7b.py`, 8 tests added)

- `test_progress_bar_has_eta_tokens_rate_and_plain_log_lines`: captures tqdm
  stderr postfix (`tokens=N/64`, `tok/s=...`, `ETA=...`) and stdout plain
  `[train]` lines (2 lines for 4 steps at `log_every=2`, no `\r`, all fields).
- `test_stage7b_cli_defaults_log_every_and_checkpoint_cadence`: asserts
  defaults `log_every=25`, `save_every_min=20`, `keep_last=2`, sync defaults in
  train and sweep parsers.
- `test_status_prints_percent_done_tokens_eta_checkpoint_time_val_loss`: checks
  `percent_done=30.0`, tokens seen/total, checkpoint UTC time from mtime,
  last val loss in dict, formatted output and CLI output.
- `test_each_saved_checkpoint_is_synced_immediately_and_pruned_to_two`: checks
  periodic saves all appear in Drive sync dir, local prune keeps last 2, sync
  pointer/state/logs/summary updated.
- `test_launch_parse_paths_command_and_resume_guard`: path derivation,
  passthrough args, `-u`, `--resume auto`, log path, rejection of
  `--resume none`, missing identity exits.
- `test_launch_dry_run_finds_latest_sync_checkpoint_or_reports_fresh`: valid
  Drive checkpoint discovery with step, fresh start message, no log/dry-run
  side effects.
- `test_launch_resumes_from_drive_foreground_unbuffered_and_logs`: seeds a
  step-1/2 checkpoint in Drive, deletes local run dir, runs `launch.main` with
  a tiny CPU manifest; asserts log header/command/child output
  (`[resume] loaded`, `[train] step 2/2`), restored metrics rows `[1, 2]`,
  completed summary, and that a second identical run appends another launch
  header and keeps train rows `[1, 2]` (no restart).
- `test_notebook_has_idempotent_setup_and_monitor_cells`: notebook contains
  idempotent setup guards, monitor cell with `--run-dir`, launch cell and
  checkpoint documentation.

## Test results

Environment: `/home/bilal/.venvs/s4venv`, Python 3.14.4, torch 2.16.0+cpu
(no GPU), numpy 2.5.5, pytest 9.2.0.

```
python -m pytest -q
267 passed, 1 skipped in 171.83s (0:02:51)
```

Stage 7A baseline was 260 collected tests; Stage 7B adds 8 (268 collected):
267 pass on CPU, 1 skipped (`test_stage7a.py` real CUDA-tensor test).

Golden check: `tests/test_golden.py` passes unchanged; no edits under
`tests/golden/` or `src/LLM_arch/`.

## Not verified here

- A real Colab/T4 run of `colab/launch.py` (Drive mount, CUDA fp16,
  foreground log streaming over Drive): the launcher's subprocess streaming,
  log append and resume path were exercised end-to-end on CPU with the same
  `src.train` CLI and a Drive-shaped sync directory in tests.
- GPU fp16 GradScaler resume remains covered by earlier Stage 7A analysis;
  this stage did not change AMP/training forward code.