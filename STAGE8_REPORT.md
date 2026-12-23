# Stage 8 report — survive short GPU sessions and run on Kaggle (T4 x2)

Goal from `todo.txt`: make training survive short / limited GPU sessions and run on
Kaggle (T4 x2, ~12 h sessions, ~30 GPU-h/week, 20 GB working dir, internet on).
No model forward changes; golden tests untouched (and still passing); CPU tests only.

All seven todo items are implemented and covered by `tests/test_stage8.py`
(15 new tests). Full suite: **282 passed, 1 skipped** (the CUDA-only skip) with
CPU torch 2.16.0.

## 1. Wall-clock pause / resume and signals

`src/train.py` adds `--max-wallclock-min N` and a `PauseController`:

* The deadline starts when training is launched (after CLI data/config setup,
  before model init / resume) and is checked **after each completed step**.
  When it has elapsed the loop finishes the step it is in, then stops before
  evaluation, periodic save or the post-loop final eval.
* The pause path calls `save_run_checkpoint(completed_steps)` so the checkpoint
  holds everything needed for exact resume: config, model, optimizer,
  scheduler, GradScaler/scaler, torch/numpy/python/CUDA RNG, data-loader state
  (`data_state` or legacy `generator_state`), step/tokens/curves/metrics state.
  With `--sync-dir`/`--state-root` the checkpoint is synced immediately.
* Writes a `PAUSED` marker (JSON: `step`, `reason`, `max_wallclock_min`,
  `tokens_seen`, `timestamp`) in the run dir and the sync/state dir, writes
  `summary.json` with `status="paused"`, `paused=true`, `pause_reason`,
  `paused_step`, prints `[paused] ...` and returns normally -> CLI exit code 0.
* Re-running the same command (default `--resume auto`) loads the latest
  checkpoint, clears the `PAUSED` markers and continues from the exact step.
  A completed final step never pauses: a finished run still reports `complete`.
* SIGTERM and SIGINT are handled the same way. `main()` installs signal
  handlers through `PauseController.install()` and restores previous handlers
  in `finally`; the handler only sets a flag, and the loop pauses between steps
  (mid-step signals finish that step first). Both signals are tested through
  real subprocesses (`--max-wallclock-min 5`, signal sent after the first
  `[train]` line): exit 0, `PAUSED` marker + full checkpoint + paused summary.

Verified by test: a CPU tiny run paused after step 1 by
`max_wallclock_min=1e-6` and resumed with `--resume auto` reproduces the
uninterrupted run's step losses, final val loss, token count and weights.

## 2. Checkpoint cadence and rotation

* Default `--save-every-min` changed from 20 to **10 minutes** in `src/train.py`
  and `colab/sweep.py` (existing Stage 7B default test updated to 10).
* `--keep-last 2` (local) and `--sync-keep-last 2` remain the defaults; every
  saved checkpoint is still synced to Drive/Kaggle immediately after saving
  (inside `save_run_checkpoint`, unchanged).
* `colab/run.ipynb` text updated to the 10-minute cadence.

## 3. Storage abstraction and Kaggle backend

New `src/storage.py`:

| backend | detection | state root | work root | data search |
|---|---|---|---|---|
| `kaggle` | `/kaggle/working` or `/kaggle/input` exists, or `KAGGLE_KERNEL_RUN_TYPE`/`KAGGLE_URL_BASE` env | `/kaggle/working/state` | `/kaggle/working/work` | `/kaggle/input` (prefers `chunk_000`) |
| `colab` | `/content/drive` exists | `/content/drive/MyDrive/our_llm` | `/content/work` | existing behavior |
| `local` | otherwise | `./state` | `./work` | none |

* `--state-root` is accepted by `src.train`, `colab/launch.py`, `colab/sweep.py`,
  `kaggle/run_pair.py`, `kaggle/push_state.py`, `kaggle/pull_state.py` and
  `kaggle/upload_data.py`. `--drive-root` is kept as a legacy alias (passing
  both raises an error). Per-run state dir is `<state-root>/runs/<run name>`.
* `src.train` without `--sync-dir`/`--state-root` auto-enables syncing to
  `/kaggle/working/state/runs/<run name>` when on Kaggle.
* `storage.choose_data_manifest` walks the input roots and picks the manifest
  whose path mentions `chunk_000` (with shard files next to it) first.
* `colab/run.ipynb` keeps its config-cell Drive path (existing tests require
  it); launcher/sweep code no longer hardcodes Drive defaults.

### Kaggle state push / pull (`kaggle/push_state.py`, `kaggle/pull_state.py`)

Implementation lives in `src/kaggle_state.py`:

* Snapshot contents: **one** full checkpoint (latest via `latest.json` /
  newest `step_*.pt`), `best.pt`, `checkpoints/latest.json`, `metrics.jsonl`,
  `summary.json`, `train.log`, `sync_state.json` when present. Older full
  checkpoints are not uploaded.
* Files are staged flat at the Dataset root (`step_<N>.pt`, `best.pt`,
  `latest.json`, ...) because the Kaggle API's default upload **skips
  sub-directories**. `state_manifest.json` records each file's `size`,
  `sha256` and original relative path (`rel`), and `pull_state` restores the
  original `checkpoints/` layout (plus `latest.json` if absent).
* Staging uses hardlinks when on the same filesystem, so it does not double
  disk usage on Kaggle.
* Size check: total staged bytes must be **< 19 GB** (19,000,000,000 bytes,
  stricter than 19 GiB); otherwise `StateSizeError` is raised before any API
  call. `--max-bytes` overrides the limit (used by tests).
* Authentication: `apply_kaggle_secrets` reads `KAGGLE_USERNAME`/`KAGGLE_KEY`
  (legacy API key) or `KAGGLE_API_TOKEN` (KGAT access token) from the
  environment, then Kaggle Secrets (`kaggle_secrets.UserSecretsClient`,
  secrets named `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_API_TOKEN`), then
  `~/.kaggle/kaggle.json`. The notebook setup cell also copies Secrets into the
  environment so CLI subprocesses inherit them.
* Dataset per run: private Dataset `our-llm-state-<run-slug>` under the user's
  account (slug deterministic, lowercase/hyphens, <= 50 chars, truncated with a
  hash suffix if long), `dataset-metadata.json` with `isPrivate: true`.
  `dataset_list(user, search=slug)` decides between `dataset_create_new`
  (`public=False`) and `dataset_create_version`; each session creates a new
  version.
* `pull_state` downloads with `dataset_download_files(unzip=True)`, verifies
  every file's size + sha256 against `state_manifest.json` (tampered files
  raise `StateVerificationError`), then atomically copies files into
  `<state-root>/runs/<run>/...`. `--missing-ok` makes an absent dataset a
  no-op (used by the idempotent notebook cell).
* Tests cover: round-trip push/pull with a mocked Kaggle API (exactly one full
  checkpoint uploaded, best/metrics/summary/log present, files restored and
  verified, `latest.json` works), second push -> new dataset version, size
  rejection, Secrets -> env population, missing dataset with/without
  `--missing-ok`, and verification failure on tampering.
* `--dry-run` in `push_state.py` stages + size-checks without touching the API.

## 4. Parallel pair runner (`kaggle/run_pair.py`)

* Two modes:
  * `--specs SPEC_A SPEC_B`: sweep specs (`model_type:preset:variant:seed`),
    defaults from `--sweep-flags` (shell-quoted sweep CLI flags). Reuses
    `colab.sweep.parse_args` / `resolve_sweep_paths` / `config_from_args` /
    `build_run_plan` / `build_train_command` and `colab.sweep` was refactored
    to expose those helpers.
  * `--config pair.json`: `{"runs": [{"name", "args"}], "common_args": [...],
    "max_wallclock_min": ...}` for arbitrary commands (tests).
* Each run gets its own `--run-dir <work>/runs/<name>`, `--sync-dir
  <state-root>/runs/<name>`, `train.log` under its state dir, `-u` unbuffered
  python, `--resume auto`, and the **same** `--max-wallclock-min` appended to
  both (default 690 min = 11.5 h, leaving 30 min of a 12 h session to push).
* Children are spawned with `CUDA_VISIBLE_DEVICES=0` and `1` respectively.
* If either child exits non-zero, run_pair prints `[error] <name> exited with
  code N; see log ...`, waits for the other, writes
  `<work>/pair_summary.json`, prints the failed run list and returns exit code
  1 (clean exit 0, including a pause, is success; the summary status
  `complete`/`paused` is printed per run).
* Memory discipline: logs are redirected straight to files (no in-memory pipe
  buffering), the sharded loader uses read-only `np.memmap` (`MMapShards`), and
  children inherit low-memory env defaults: `MALLOC_ARENA_MAX=2`,
  `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TOKENIZERS_PARALLELISM=false`,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `PYTHONUNBUFFERED=1`.
  `src.train` also calls glibc `malloc_trim(0)` every 100 steps to return free
  heap pages to the OS.
* Tests: dry-run spec expansion checks GPU env, distinct dirs/logs, same
  `--max-wallclock-min`, resume auto, unbuffered and manifest flags; config
  mode runs two real tiny CPU jobs in parallel and reports a failing child.

## 5. Kaggle notebook (`kaggle/run.ipynb`)

Idempotent cells in order (every code cell parses with `ast.parse`):

1. Config: repo URL/branch, `/kaggle/working/state`, `/kaggle/working/work`,
   `/kaggle/input`, run specs (default `moe:gqa2_mla224:gqa:123` and
   `moe:gqa2_mla224:mla:123`, one per GPU), `MAX_WALLCLOCK_MIN = 690`,
   `TOTAL_TOKENS = 2.6e9`, sweep flags.
2. Setup (idempotent): creates state/work/`.staging`, clones repo only if
   `(REPO_DIR / ".git").exists()` is false, fetch/checkout/pull, installs
   `requirements-colab.txt` (no torch reinstall; `kaggle>=1.6` added to that
   file), loads Kaggle Secrets into `KAGGLE_*` env vars, prints torch/GPU info.
3. Data: finds `manifest.json` under `/kaggle/input` (via
   `storage.choose_data_manifest`, fallback `/kaggle/input/our-llm-data-chunk-000/manifest.json`,
   error hint to `kaggle/upload_data.py`), runs `src.sharded_data verify`.
4. Pull state: `kaggle/pull_state.py --run <name> --state-root ... --missing-ok`
   for each run.
5. Train: `kaggle/run_pair.py --specs ... --state-root ... --work-dir ...
   --data-manifest ... --max-wallclock-min ... --sweep-flags ...`; prints the
   return code (errors are already reported per run).
6. Push state: `kaggle/push_state.py --run <name> ...` for each run, collects
   failures without aborting the other push.
7. Monitor: prints the last **5 plain `[train]` lines** per run via
   `kaggle/monitor.py:print_last_train_lines` (reads the log, ignores tqdm
   output and `#`/`[launch]` headers).

## 6. Data upload script (`kaggle/upload_data.py`)

`python kaggle/upload_data.py --chunk-dir path/to/chunk_000 --dataset-name
our-llm-data-chunk-000` verifies the manifest (sizes + sha256 by default),
stages `manifest.json` + train/val shard files into a temp dir, writes private
dataset metadata, and creates/updates the Dataset with the same Kaggle API
credential path and size check (`--max-bytes`, default 19 GB). It prints the
expected notebook input path `/kaggle/input/our-llm-data-chunk-000/manifest.json`.
The notebook data cell reads the chunk from `/kaggle/input` directly (read-only
memmap, no copy into `/kaggle/working`). Tested with the mocked API.

## 7. Tests and verification

* `tests/test_stage8.py` (15 tests): storage detection / `--state-root` /
  manifest discovery, sweep state root, wall-clock pause + exact resume vs
  uninterrupted, `PauseController` clock/request, SIGTERM and SIGINT subprocess
  pauses, mocked push/pull round-trip + versioning + size + secrets + missing +
  verification failure, mock-API chunk upload, run_pair dry-run + real parallel
  CPU runs + error reporting, notebook structure + monitor last-5 lines.
* Existing test updated: Stage 7B default cadence assertion 20 -> 10. Golden
  model tests and model forward code untouched.
* Run: `PYTHONPATH=. python -m pytest -q` -> **282 passed, 1 skipped**.
  (`make test` / `uv run pytest -q` in a normal uv environment.)

## Exact Kaggle setup steps

Prerequisites: a Kaggle account with phone verification (GPU quota), internet
enabled per notebook session, and the private data Dataset uploaded once.

1. **Create Kaggle API credentials.**
   Kaggle -> account menu -> Settings -> API -> **Create New Token** downloads
   `kaggle.json` (`{"username": ..., "key": ...}`). Alternatively create a
   KGAT_ API token. Keep the username and key/token out of the repo.
2. **Add secrets to the Kaggle notebook.**
   In the notebook: Add-ons -> Secrets -> add `KAGGLE_USERNAME` = your username
   and `KAGGLE_KEY` = the API key from `kaggle.json` (or add
   `KAGGLE_API_TOKEN` = the KGAT token). Attach both secrets to the notebook.
   The secret names match what `apply_kaggle_secrets` and the notebook setup
   cell look for.
3. **Upload the prepared data chunk (once).**
   Locally (or in any terminal with internet + the credentials in the
   environment, e.g. `export KAGGLE_USERNAME=... KAGGLE_KEY=...`):
   ```bash
   python kaggle/upload_data.py --chunk-dir /path/to/chunk_000 \
       --dataset-name our-llm-data-chunk-000
   ```
   This uploads `manifest.json` + shards (~1.3 GB) as a private Dataset. Note
   the printed input path: `/kaggle/input/our-llm-data-chunk-000/manifest.json`.
   If the dataset already exists, the script creates a new version.
4. **Create the Kaggle notebook.**
   Create a new Notebook (or upload/import `kaggle/run.ipynb`). Set:
   * Settings -> Accelerator: **GPU T4 x2**
   * Settings -> **Internet: On**
   * Settings -> Persistence: Files (20 GB `/kaggle/working`)
   * Add Input -> Datasets -> your new `our-llm-data-chunk-000` dataset
   * Add-ons -> Secrets -> attach `KAGGLE_USERNAME` and `KAGGLE_KEY`
     (or `KAGGLE_API_TOKEN`)
5. **Run the cells in order.**
   * `Config`: adjust `RUN_SPECS`, `MAX_WALLCLOCK_MIN` (690 default leaves
     30 min inside the 12 h session), `TOTAL_TOKENS` if needed.
   * `Setup`: clones `BRANCH` (default `main`, set it to the branch containing
     Stage 8 if not merged yet), installs non-torch requirements, loads secrets,
     prints both GPUs.
   * `Data`: verifies the `/kaggle/input` manifest.
   * `Pull state`: no-op on the very first session; restores later sessions.
   * `Train`: starts the two runs in parallel on GPU 0 and GPU 1. Each writes
     checkpoints every 10 min (keep last 2) to `/kaggle/working/state/runs/<run>`,
     logs to `<state>/runs/<run>/train.log`, and pauses cleanly at
     `--max-wallclock-min` (or on SIGTERM/SIGINT/session stop) leaving `PAUSED`.
   * `Push state`: uploads/updates the private Dataset `our-llm-state-<run>`
     for each run (one full checkpoint + `best.pt` + metrics + summary + log,
     < 19 GB check).
   * `Monitor`: re-run any time to print the last 5 plain `[train]` lines per
     run.
6. **Next session.** Open the same notebook; settings/secrets/input persist.
   Re-run Setup -> Data -> Pull state -> Train -> Push state. Pull restores the
   latest snapshot and `run_pair` resumes both runs with `--resume auto` from
   the exact step (`PAUSED` markers are cleared). Each push creates a new
   Dataset version. If a session ends without Push, only the last pushed
   snapshot survives; the `690` minute wall-clock pause is sized to leave time
   for the Push cell before the 12 h cutoff.
7. **GPU-hour budget.** T4 x2 uses 2 GPU-hours per wall-clock hour. A full
   `MAX_WALLCLOCK_MIN=690` session is ~11.5 h x 2 = ~23 GPU-hours; the
   ~30 GPU-h/week quota covers roughly one full session plus a short top-up.
   Split the run plan accordingly (pause and resume is exact, so partial
   sessions are safe).

### Size / disk notes for Kaggle

* Default 133.7M fp32 training state checkpoint is ~2.2 GB
  (weights + Adam moments in fp64/fp32 + scheduler/RNG). Local run dir keeps
  last 2 (~4.4 GB + `best.pt` ~0.5 GB); state dir keeps last 2 + best
  (~5 GB); with 1.3 GB data + repo + staging hardlinks this stays within the
  20 GB `/kaggle/working` limit.
* `push_state` stages with hardlinks on the same filesystem and only uploads
  one full checkpoint + `best.pt` + logs/metrics/summary (~2.7 GB typical),
  rejecting snapshots >= 19 GB (19,000,000,000 bytes).

### Files added / changed

Added: `src/storage.py`, `src/kaggle_state.py`, `kaggle/__init__.py`,
`kaggle/push_state.py`, `kaggle/pull_state.py`, `kaggle/run_pair.py`,
`kaggle/upload_data.py`, `kaggle/monitor.py`, `kaggle/run.ipynb`,
`tests/test_stage8.py`, `STAGE8_REPORT.md`.

Changed: `src/train.py` (pause controller/signals, `--max-wallclock-min`,
`--state-root`, 10-min default, malloc_trim, paused summary/metrics),
`src/checkpoint.py` (`PAUSED_NAME`), `colab/launch.py` & `colab/sweep.py`
(storage/`--state-root`, 10-min default, helper refactor), `colab/run.ipynb`
(10-min text), `requirements-colab.txt` (`kaggle>=1.6`),
`tests/test_stage7b.py` (cadence 10), `AGENT.md`.