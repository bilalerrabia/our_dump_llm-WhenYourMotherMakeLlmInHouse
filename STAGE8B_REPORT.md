# Stage 8B report — fix top-level `kaggle/` package shadowing the pip `kaggle` package

Bug: the repository's top-level `kaggle/` directory (with `__init__.py`) shadowed the
installed pip package `kaggle` whenever the repo root or cwd was on `sys.path`.
`src/kaggle_state.py` imports `from kaggle.api.kaggle_api_extended import KaggleApi`,
so the import resolved to the local helper package and failed with a misleading
`[pull] error: the 'kaggle' package is required` even when `kaggle` 1.8.4 was
installed and authenticating fine.

All six todo items are implemented; model forward code and golden tests are
untouched.

## 1. Rename `kaggle/` -> `kaggle_tools/`

Renamed the directory with `git mv` (history preserved) and updated every
reference:

* imports: `tests/test_stage8.py` (`from kaggle_tools import monitor/run_pair`,
  `from kaggle_tools.upload_data import upload_chunk_dataset`) and the notebook
  monitor cell (`from kaggle_tools.monitor import print_last_train_lines`).
* script paths/docstrings: `kaggle_tools/pull_state.py`, `kaggle_tools/push_state.py`,
  `kaggle_tools/upload_data.py`, `kaggle_tools/run_pair.py`, and
  `src/kaggle_state.py`'s dataset description.
* `kaggle_tools/run.ipynb`: all `kaggle/...` script references, the
  `REPO_DIR / "kaggle"` path cells (`pull_state.py`, `run_pair.py`,
  `push_state.py`), the error hint in the data cell, markdown references, and
  the monitor import.
* docs/tests: `AGENT.md`, `pythonpath`/path assertions in
  `tests/test_stage8.py` (`ROOT / "kaggle_tools" / "run.ipynb"`).
* `src/kaggle_state.py` still imports the pip package as
  `from kaggle.api.kaggle_api_extended import KaggleApi` — now unshadowed.

Checked no `kaggle/` helper directory remains at the repo root and no tracked
reference to the old paths/imports remains.

## 2. Pin the Kaggle API client

`requirements-colab.txt` now pins `kaggle>=1.7,<2` (1.8.4 verified working;
2.x untested), with the comment updated to `kaggle_tools/...`.

## 3. Notebook setup cell installs with the kernel Python

The Setup cell already installs requirements via
`subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
str(REPO_DIR / "requirements-colab.txt")], check=True)`, so it targets the
kernel Python (`/usr/bin/python3` on Kaggle) rather than `/usr/local/bin/pip`.
The notebook test now asserts that exact `[sys.executable, "-m", "pip",
"install"` invocation is present.

## 4. Import-error handler reports the original exception

`src/kaggle_state.py:get_kaggle_api` now raises:

```
the `kaggle` package is required (pip install 'kaggle>=1.7,<2'): <repr(exc)>
```

so the CLI error (`[pull] error: ...` / `[push] error: ...`) includes the
original exception's `repr` instead of only a generic install hint.

## 5. Regression tests

Added to `tests/test_stage8.py`:

* `test_kaggle_api_loader_resolves_pip_package_with_repo_root_first`: builds a
  fake `kaggle` package (`kaggle/api/kaggle_api_extended.py` with `KaggleApi`)
  in a temp dir, runs a subprocess with the repo root inserted **first** on
  `sys.path`, imports `src.kaggle_state`, calls `get_kaggle_api`, and asserts the
  client came from the fake installed package (module
  `kaggle.api.kaggle_api_extended`, package file under the fake site dir,
  authenticated) and that no top-level `kaggle/` folder exists in the repo.
* `test_kaggle_api_import_error_reports_original_exception`: sets
  `sys.modules["kaggle"] = None` and checks the raised `KaggleStateError`
  contains the original `ModuleNotFoundError` repr.

## 6. Verification

* `PYTHONPATH=. /home/bilal/venv-ourllm/bin/python -m pytest -q` (Python 3.14.4,
  torch 2.16.0+cpu): **284 passed, 1 skipped** (the existing CUDA-only skip).
* `tests/test_stage8.py` alone: **17 passed** (15 existing + 2 new).
* Golden tests and model forward code remain unchanged.