"""Storage backend abstraction: Colab Drive, Kaggle and local directories.

Every launcher resolves its persistent *state root* and its local *work root*
through this module. Hardcoded Drive paths are only defaults chosen after
auto-detecting the runtime:

* **kaggle** -- ``/kaggle/working`` (or ``/kaggle/input``) exists; state goes to
  ``/kaggle/working/state`` and scratch work to ``/kaggle/working/work``; the
  read-only data mount ``/kaggle/input`` is searched for shard manifests.
* **colab** -- ``/content/drive`` exists; state defaults to the old Drive path
  ``/content/drive/MyDrive/our_llm`` and work to ``/content/work``.
* **local** -- anything else: ``state/`` and ``work/`` relative to cwd.

``--state-root`` overrides the state root on every launcher (``launch.py``,
``sweep.py``, ``run_pair.py``, ``push_state.py``, ``pull_state.py`` and
``src.train``); ``--drive-root`` stays accepted as a legacy alias.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

KAGGLE_WORKING = "/kaggle/working"
KAGGLE_INPUT = "/kaggle/input"
KAGGLE_STATE_ROOT = "/kaggle/working/state"
KAGGLE_WORK_ROOT = "/kaggle/working/work"

COLAB_DRIVE = "/content/drive"
COLAB_STATE_ROOT = "/content/drive/MyDrive/our_llm"
COLAB_WORK_ROOT = "/content/work"

LOCAL_STATE_ROOT = "state"
LOCAL_WORK_ROOT = "work"

MANIFEST_NAME = "manifest.json"
RUNS_DIRNAME = "runs"


@dataclass(frozen=True)
class StorageConfig:
    """Resolved paths for one runtime."""

    backend: str
    state_root: str
    work_root: str
    input_roots: tuple[str, ...]
    data_manifest: str | None = None

    @property
    def is_kaggle(self) -> bool:
        return self.backend == "kaggle"

    def runs_state_root(self) -> str:
        return os.path.join(self.state_root, RUNS_DIRNAME)

    def run_state_dir(self, run_name: str) -> str:
        return os.path.join(self.state_root, RUNS_DIRNAME, run_name)

    def run_work_dir(self, run_name: str) -> str:
        return os.path.join(self.work_root, RUNS_DIRNAME, run_name)


def detect_backend(
    *,
    kaggle_working: str | None = None,
    kaggle_input: str | None = None,
    colab_drive: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Auto-detect kaggle / colab / local, checking paths and env markers."""
    env = os.environ if env is None else env
    working = KAGGLE_WORKING if kaggle_working is None else kaggle_working
    input_root = KAGGLE_INPUT if kaggle_input is None else kaggle_input
    drive = COLAB_DRIVE if colab_drive is None else colab_drive
    if env.get("KAGGLE_KERNEL_RUN_TYPE") or env.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if (working and os.path.isdir(working)) or (
        input_root and os.path.isdir(input_root)
    ):
        return "kaggle"
    if drive and os.path.isdir(drive):
        return "colab"
    return "local"


def default_state_root(backend: str) -> str:
    if backend == "kaggle":
        return KAGGLE_STATE_ROOT
    if backend == "colab":
        return COLAB_STATE_ROOT
    return LOCAL_STATE_ROOT


def default_work_root(backend: str) -> str:
    if backend == "kaggle":
        return KAGGLE_WORK_ROOT
    if backend == "colab":
        return COLAB_WORK_ROOT
    return LOCAL_WORK_ROOT


def find_manifests(root: str | None) -> list[str]:
    """Every ``manifest.json`` under ``root`` (sorted, missing root -> [])."""
    if not root or not os.path.isdir(root):
        return []
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if MANIFEST_NAME in filenames:
            found.append(os.path.join(dirpath, MANIFEST_NAME))
    return sorted(found)


def choose_data_manifest(roots) -> str | None:
    """Pick the best prepared shard manifest among ``roots``.

    Prefers a manifest whose path mentions ``chunk_000`` (the Stage 6 data
    chunk uploaded as a Kaggle Dataset), then any manifest inside a dataset
    directory containing at least one shard file next to it.
    """
    if isinstance(roots, (str, os.PathLike)):
        roots = [roots]
    candidates: list[str] = []
    for root in roots or ():
        candidates.extend(find_manifests(str(root)))
    if not candidates:
        return None

    def score(path: str) -> tuple:
        parent = os.path.dirname(path)
        haystack = (path + " " + os.path.basename(parent)).lower()
        s = 0
        if "chunk_000" in haystack:
            s += 10
        try:
            names = os.listdir(parent)
        except OSError:
            names = []
        if any(name.endswith((".bin", ".npy", ".u16", ".u32")) for name in names):
            s += 2
        if "our-llm" in haystack or "our_llm" in haystack:
            s += 1
        return (-s, path)

    return sorted(candidates, key=score)[0]


def resolve_storage(
    state_root: str | None = None,
    work_root: str | None = None,
    work_dir: str | None = None,
    drive_root: str | None = None,
    *,
    backend: str | None = None,
    env: Mapping[str, str] | None = None,
    data_manifest: str | None = None,
) -> StorageConfig:
    """Resolve the storage backend and absolute state/work roots.

    ``drive_root`` is the legacy alias for ``state_root``; passing both is an
    error. Explicit roots are expanded and made absolute.
    """
    if state_root is not None and drive_root is not None:
        raise ValueError("pass either --state-root or --drive-root, not both")
    resolved_backend = backend or detect_backend(env=env)
    chosen_state = state_root if state_root is not None else drive_root
    if chosen_state is None:
        chosen_state = default_state_root(resolved_backend)
    chosen_work = work_root if work_root is not None else work_dir
    if chosen_work is None:
        chosen_work = default_work_root(resolved_backend)
    input_roots: tuple[str, ...] = ()
    if resolved_backend == "kaggle" and os.path.isdir(KAGGLE_INPUT):
        input_roots = (KAGGLE_INPUT,)
    manifest = data_manifest
    if manifest is None:
        manifest = choose_data_manifest(input_roots)
    return StorageConfig(
        backend=resolved_backend,
        state_root=os.path.abspath(os.path.expanduser(str(chosen_state))),
        work_root=os.path.abspath(os.path.expanduser(str(chosen_work))),
        input_roots=input_roots,
        data_manifest=manifest,
    )


def run_sync_dir(state_root: str, run_name: str) -> str:
    """``<state_root>/runs/<run_name>`` (persistent per-run state dir)."""
    return os.path.join(
        os.path.abspath(os.path.expanduser(str(state_root))),
        RUNS_DIRNAME,
        run_name,
    )


def run_state_dir(state_root: str, run_name: str) -> str:
    """Alias for :func:`run_sync_dir` (persistent per-run state dir)."""
    return run_sync_dir(state_root, run_name)


def find_data_manifest(storage: StorageConfig) -> str | None:
    """Return the discovered data manifest for a resolved storage config."""
    return storage.data_manifest or choose_data_manifest(storage.input_roots)