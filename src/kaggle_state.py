"""Kaggle Datasets state push/pull for a single training run.

Each run owns a *private* Kaggle Dataset named ``<prefix>-<run-slug>`` (for
example ``our-llm-state-moe-mla-gqa2-mla224-s123``). The uploaded snapshot holds
exactly what is needed to resume on a fresh Kaggle session:

* one full checkpoint (``step_<N>.pt`` + ``latest.json``), uploaded flat at the
  dataset root and restored under ``checkpoints/`` on pull
* ``checkpoints/best.pt`` (weights-only best model, when present)
* ``metrics.jsonl``, ``summary.json``, ``train.log`` (and ``sync_state.json``)
* ``state_manifest.json`` with sizes + sha256 hashes for verification

Credentials come from the environment (``KAGGLE_USERNAME`` + ``KAGGLE_KEY`` or
``KAGGLE_API_TOKEN``), then Kaggle Secrets (``kaggle_secrets.UserSecretsClient``)
when running inside a Kaggle notebook, then ``~/.kaggle/kaggle.json``.

All uploads are rejected when the staged snapshot is >= 19 GB, leaving room
inside Kaggle's 20 GB ``/kaggle/working`` budget.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone

from src import checkpoint as ckpt_ops
from src import storage
from src.data_format import atomic_write_json
from src.drive_sync import atomic_copy_file, sha256_file

KAGGLE_STATE_MAX_BYTES = 19 * 1000**3  # 19 GB (stricter than 19 GiB)
STATE_DATASET_PREFIX = "our-llm-state"
STATE_MANIFEST_NAME = "state_manifest.json"
DATASET_METADATA_NAME = "dataset-metadata.json"
CORE_STATE_FILES = ("metrics.jsonl", "summary.json", "train.log")
CREDENTIAL_ENV_KEYS = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
_CHUNK = 1 << 20


class KaggleStateError(RuntimeError):
    """Base error for state transfer failures."""


class StateNotFoundError(KaggleStateError):
    """The run's Kaggle Dataset does not exist (yet)."""


class StateSizeError(KaggleStateError):
    """The staged state snapshot is too large to upload."""


class StateVerificationError(KaggleStateError):
    """A downloaded/staged file failed its size or sha256 check."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify(text: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return out or "run"


def dataset_slug(run_name: str, prefix: str = STATE_DATASET_PREFIX) -> str:
    """Deterministic Kaggle dataset slug (<= 50 chars, lowercase + hyphens)."""
    base = f"{slugify(prefix)}-{slugify(run_name)}"
    if len(base) > 50:
        digest = hashlib.sha256(str(run_name).encode("utf-8")).hexdigest()[:6]
        head = base[: 50 - 7].rstrip("-")
        base = f"{head}-{digest}"
    return base


def _safe_title(text: str, fallback: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9 _.-]+", " ", str(text)).strip()
    clean = re.sub(r"\s+", " ", clean)
    if len(clean) < 6:
        clean = fallback
    return clean[:50]


def _get_secret(name: str, secrets_getter=None) -> str | None:
    if secrets_getter is not None:
        try:
            value = secrets_getter(name)
        except Exception:
            return None
        return value or None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
    except Exception:
        return None
    try:
        client = UserSecretsClient()
        return client.get_secret(name) or None
    except Exception:
        return None


def apply_kaggle_secrets(env=None, secrets_getter=None) -> dict:
    """Populate ``KAGGLE_*`` env vars from env, Secrets, or kaggle.json.

    Returns a ``{key: present}`` summary. Never raises; callers that need
    credentials should check that at least one auth variable is present.
    """
    env = os.environ if env is None else env
    summary = {key: bool(env.get(key)) for key in CREDENTIAL_ENV_KEYS}
    if any(summary.values()):
        return summary
    for name in CREDENTIAL_ENV_KEYS + ("KAGGLE_TOKEN",):
        if env.get(name):
            summary[name] = True
            continue
        value = _get_secret(name, secrets_getter)
        if value:
            env[name] = value
            if name in summary:
                summary[name] = True
    if not any(env.get(key) for key in CREDENTIAL_ENV_KEYS):
        path = os.path.expanduser("~/.kaggle/kaggle.json")
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if data.get("username"):
                    env.setdefault("KAGGLE_USERNAME", data["username"])
                if data.get("key"):
                    env.setdefault("KAGGLE_KEY", data["key"])
            except Exception:
                pass
    return {key: bool(env.get(key)) for key in CREDENTIAL_ENV_KEYS}


def get_kaggle_api(api=None, *, apply_secrets: bool = True):
    """Return an authenticated Kaggle API client (or the injected fake)."""
    if api is not None:
        return api
    if apply_secrets:
        apply_kaggle_secrets()
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on install
        raise KaggleStateError(
            "the `kaggle` package is required "
            f"(pip install 'kaggle>=1.7,<2'): {exc!r}"
        ) from exc
    client = KaggleApi()
    client.authenticate()
    return client


def resolve_username(api, username: str | None = None, env=None) -> str:
    env = os.environ if env is None else env
    if username:
        return str(username)
    if env.get("KAGGLE_USERNAME"):
        return str(env["KAGGLE_USERNAME"])
    config_values = getattr(api, "config_values", None)
    if isinstance(config_values, dict):
        for key in ("username", "user", "username_slug"):
            if config_values.get(key):
                return str(config_values[key])
    getter = getattr(api, "get_config_value", None)
    if callable(getter):
        try:
            value = getter("username")
            if value:
                return str(value)
        except Exception:
            pass
    path = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                value = json.load(handle).get("username")
            if value:
                return str(value)
        except Exception:
            pass
    raise KaggleStateError(
        "could not determine Kaggle username; pass --username or set KAGGLE_USERNAME"
    )


def dataset_exists(api, username: str, slug: str) -> bool:
    """True when ``username/slug`` exists (dataset_list with status fallback)."""
    ref = f"{username}/{slug}".lower()
    try:
        items = api.dataset_list(user=username, search=slug)
    except Exception:
        items = None
    if items is not None:
        for item in items:
            if isinstance(item, dict):
                candidates = [
                    item.get("ref"),
                    item.get("slug"),
                    item.get("datasetSlug"),
                    item.get("datasetSlugRef"),
                ]
            else:
                candidates = [
                    getattr(item, "ref", None),
                    getattr(item, "slug", None),
                    getattr(item, "datasetSlug", None),
                    getattr(item, "datasetSlugRef", None),
                ]
            for candidate in candidates:
                if not candidate:
                    continue
                text = str(candidate).lower()
                if text == ref or text == slug.lower() or text.endswith("/" + slug.lower()):
                    return True
        return False
    try:
        status = api.dataset_status(ref)
        return bool(status)
    except Exception:
        return False


def _latest_full_checkpoint(run_state_dir: str) -> str | None:
    ckpt_dir = os.path.join(run_state_dir, ckpt_ops.CHECKPOINT_DIRNAME)
    pointer = os.path.join(ckpt_dir, ckpt_ops.LATEST_NAME)
    if os.path.isfile(pointer):
        try:
            with open(pointer, "r", encoding="utf-8") as handle:
                rel = json.load(handle).get("path")
            candidate = os.path.join(ckpt_dir, str(rel))
            base = os.path.basename(candidate)
            if base.startswith("step_") and base.endswith(".pt") and os.path.isfile(candidate):
                return candidate
        except Exception:
            pass
    if not os.path.isdir(ckpt_dir):
        return None
    steps = []
    for name in os.listdir(ckpt_dir):
        if name.startswith("step_") and name.endswith(".pt"):
            try:
                number = int(name[5:-3])
            except ValueError:
                continue
            steps.append((number, os.path.join(ckpt_dir, name)))
    if not steps:
        return None
    return sorted(steps)[-1][1]


def collect_state_files(run_state_dir: str) -> dict:
    """Select the snapshot files for one run (relative paths, one full ckpt)."""
    run_state_dir = os.path.abspath(run_state_dir)
    files: list[str] = []
    checkpoint = _latest_full_checkpoint(run_state_dir)
    if checkpoint:
        files.append(
            os.path.join(
                ckpt_ops.CHECKPOINT_DIRNAME, os.path.basename(checkpoint)
            )
        )
        if os.path.isfile(
            os.path.join(run_state_dir, ckpt_ops.CHECKPOINT_DIRNAME, ckpt_ops.LATEST_NAME)
        ):
            files.append(
                os.path.join(ckpt_ops.CHECKPOINT_DIRNAME, ckpt_ops.LATEST_NAME)
            )
    best = os.path.join(
        run_state_dir, ckpt_ops.CHECKPOINT_DIRNAME, ckpt_ops.BEST_NAME
    )
    if os.path.isfile(best):
        files.append(
            os.path.join(ckpt_ops.CHECKPOINT_DIRNAME, ckpt_ops.BEST_NAME)
        )
    for name in CORE_STATE_FILES:
        path = os.path.join(run_state_dir, name)
        if os.path.isfile(path):
            files.append(name)
    sync_state = os.path.join(run_state_dir, "sync_state.json")
    if os.path.isfile(sync_state):
        files.append("sync_state.json")
    if checkpoint is None and not any(
        name in files for name in ("metrics.jsonl", "summary.json", "train.log")
    ):
        raise KaggleStateError(
            f"no checkpoint or logs found in {run_state_dir}; nothing to push"
        )
    return {
        "run_state_dir": run_state_dir,
        "checkpoint": checkpoint,
        "files": files,
        "step": _step_from_path(checkpoint),
    }


def _step_from_path(path: str | None) -> int | None:
    if not path:
        return None
    base = os.path.basename(path)
    if base.startswith("step_") and base.endswith(".pt"):
        try:
            return int(base[5:-3])
        except ValueError:
            return None
    return None


def _link_or_copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _flat_stage_name(rel: str) -> str:
    """Kaggle API dataset uploads skip sub-directories by default; flatten."""
    if rel.startswith(ckpt_ops.CHECKPOINT_DIRNAME + os.sep) or rel.startswith(
        ckpt_ops.CHECKPOINT_DIRNAME + "/"
    ):
        return os.path.basename(rel)
    return os.path.basename(rel)


def stage_run_state(
    state_root: str,
    run_name: str,
    stage_dir: str,
    *,
    max_bytes: int = KAGGLE_STATE_MAX_BYTES,
) -> dict:
    """Build the upload folder (hardlinks when possible) and size-check it.

    Files are flattened at the staging root (``step_<N>.pt``, ``best.pt``,
    ``latest.json``, ``metrics.jsonl``, ``summary.json``, ``train.log``) because
    the Kaggle API's default dataset upload skips directories; the manifest
    records each file's original relative path so :func:`pull_state` restores
    the ``checkpoints/`` layout.
    """
    run_state_dir = storage.run_state_dir(state_root, run_name)
    selection = collect_state_files(run_state_dir)
    os.makedirs(stage_dir, exist_ok=True)
    entries: dict[str, dict] = {}
    seen_flat: set[str] = set()
    total_bytes = 0
    for rel in selection["files"]:
        flat = _flat_stage_name(rel)
        if flat in seen_flat:
            raise KaggleStateError(f"staging name collision for {rel} -> {flat}")
        seen_flat.add(flat)
        src = os.path.join(run_state_dir, rel)
        dst = os.path.join(stage_dir, flat)
        _link_or_copy(src, dst)
        size = os.path.getsize(dst)
        entries[flat] = {"size": int(size), "sha256": sha256_file(dst), "rel": rel}
        total_bytes += int(size)
    if total_bytes >= max_bytes:
        raise StateSizeError(
            f"state snapshot for run {run_name} is {total_bytes:,} bytes "
            f"({total_bytes / 1000**3:.2f} GB), over the "
            f"{max_bytes / 1000**3:.2f} GB limit; prune checkpoints first"
        )
    manifest = {
        "run_name": run_name,
        "state_root": os.path.abspath(state_root),
        "step": selection["step"],
        "checkpoint": (
            os.path.basename(selection["checkpoint"])
            if selection["checkpoint"]
            else None
        ),
        "created_at": _now(),
        "total_bytes": int(total_bytes),
        "files": entries,
    }
    atomic_write_json(os.path.join(stage_dir, STATE_MANIFEST_NAME), manifest)
    selection["manifest"] = manifest
    selection["stage_dir"] = os.path.abspath(stage_dir)
    selection["total_bytes"] = int(total_bytes)
    return selection


def write_dataset_metadata(
    stage_dir: str,
    *,
    username: str,
    slug: str,
    title: str,
    description: str,
    private: bool = True,
) -> str:
    payload = {
        "title": _safe_title(title, slug),
        "id": f"{username}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
        "description": description,
        "isPrivate": bool(private),
    }
    path = os.path.join(stage_dir, DATASET_METADATA_NAME)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return path


def create_or_update_dataset(
    api,
    stage_dir: str,
    *,
    username: str,
    slug: str,
    version_notes: str,
    private: bool = True,
) -> dict:
    ref = f"{username}/{slug}"
    existed = dataset_exists(api, username, slug)
    if existed:
        api.dataset_create_version(
            folder=stage_dir, version_notes=version_notes, quiet=True
        )
    else:
        api.dataset_create_new(folder=stage_dir, public=not private, quiet=True)
    return {
        "dataset": ref,
        "url": f"https://www.kaggle.com/datasets/{ref}",
        "created": not existed,
    }


def push_state(
    state_root: str,
    run_name: str,
    *,
    dataset_name: str | None = None,
    dataset_prefix: str = STATE_DATASET_PREFIX,
    username: str | None = None,
    api=None,
    version_notes: str | None = None,
    max_bytes: int = KAGGLE_STATE_MAX_BYTES,
    private: bool = True,
    keep_stage: bool = False,
) -> dict:
    """Upload one run's state snapshot as a (new version of a) private Dataset."""
    client = get_kaggle_api(api)
    user = resolve_username(client, username)
    slug = slugify(dataset_name) if dataset_name else dataset_slug(run_name, dataset_prefix)
    os.makedirs(state_root, exist_ok=True)
    stage_parent = os.path.join(os.path.abspath(state_root), ".staging")
    os.makedirs(stage_parent, exist_ok=True)
    stage_dir = tempfile.mkdtemp(prefix=f"push-{slugify(run_name)[:20]}-", dir=stage_parent)
    try:
        staged = stage_run_state(
            state_root, run_name, stage_dir, max_bytes=max_bytes
        )
        manifest = staged["manifest"]
        write_dataset_metadata(
            stage_dir,
            username=user,
            slug=slug,
            title=f"our-llm state {run_name}",
            description=(
                f"Training state for run {run_name} (step {manifest.get('step')}, "
                f"created {manifest['created_at']}). Private; pushed by kaggle_tools/push_state.py."
            ),
            private=private,
        )
        notes = version_notes or (
            f"run {run_name} step {manifest.get('step')} "
            f"({manifest['total_bytes'] / 1e9:.2f} GB) at {manifest['created_at']}"
        )
        created = create_or_update_dataset(
            client,
            stage_dir,
            username=user,
            slug=slug,
            version_notes=notes,
            private=private,
        )
        result = {
            "run_name": run_name,
            "username": user,
            "slug": slug,
            "dataset": created["dataset"],
            "url": created["url"],
            "created": created["created"],
            "step": manifest.get("step"),
            "checkpoint": manifest.get("checkpoint"),
            "files": sorted(manifest["files"]),
            "total_bytes": manifest["total_bytes"],
            "manifest": manifest,
        }
        return result
    finally:
        if not keep_stage:
            shutil.rmtree(stage_dir, ignore_errors=True)


def _find_state_manifest(download_dir: str) -> str | None:
    direct = os.path.join(download_dir, STATE_MANIFEST_NAME)
    if os.path.isfile(direct):
        return direct
    for dirpath, _dirnames, filenames in os.walk(download_dir):
        if STATE_MANIFEST_NAME in filenames:
            return os.path.join(dirpath, STATE_MANIFEST_NAME)
    return None


def verify_download(download_dir: str, manifest_path: str) -> dict:
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    root = os.path.dirname(manifest_path)
    files = manifest.get("files") or {}
    total = 0
    for rel, meta in files.items():
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            raise StateVerificationError(f"downloaded state missing file: {rel}")
        size = os.path.getsize(path)
        if int(meta.get("size", -1)) != size:
            raise StateVerificationError(
                f"size mismatch for {rel}: {size} != {meta.get('size')}"
            )
        digest = sha256_file(path)
        if meta.get("sha256") and digest != meta["sha256"]:
            raise StateVerificationError(
                f"sha256 mismatch for {rel}: {digest} != {meta['sha256']}"
            )
        total += size
    if int(manifest.get("total_bytes", total)) != total:
        raise StateVerificationError(
            f"total size mismatch: {total} != {manifest.get('total_bytes')}"
        )
    return manifest


def pull_state(
    state_root: str,
    run_name: str,
    *,
    dataset_name: str | None = None,
    dataset_prefix: str = STATE_DATASET_PREFIX,
    username: str | None = None,
    api=None,
    max_bytes: int = KAGGLE_STATE_MAX_BYTES,
    missing_ok: bool = False,
) -> dict:
    """Download a run's state Dataset and merge it into ``<state_root>/runs/<run>``."""
    client = get_kaggle_api(api)
    user = resolve_username(client, username)
    slug = slugify(dataset_name) if dataset_name else dataset_slug(run_name, dataset_prefix)
    ref = f"{user}/{slug}"
    result = {
        "run_name": run_name,
        "dataset": ref,
        "status": "missing",
        "files": [],
        "checkpoint": None,
        "step": None,
        "verified": False,
    }
    if not dataset_exists(client, user, slug):
        if missing_ok:
            return result
        raise StateNotFoundError(
            f"Kaggle Dataset {ref} not found; nothing to pull for run {run_name}"
        )
    os.makedirs(state_root, exist_ok=True)
    temp_parent = os.path.join(os.path.abspath(state_root), ".staging")
    os.makedirs(temp_parent, exist_ok=True)
    download_dir = tempfile.mkdtemp(
        prefix=f"pull-{slugify(run_name)[:20]}-", dir=temp_parent
    )
    try:
        try:
            client.dataset_download_files(
                ref, path=download_dir, unzip=True, quiet=True
            )
        except Exception as exc:
            if missing_ok:
                return result
            raise KaggleStateError(f"failed to download dataset {ref}: {exc}") from exc
        manifest_path = _find_state_manifest(download_dir)
        if manifest_path is not None:
            manifest = verify_download(download_dir, manifest_path)
            source_root = os.path.dirname(manifest_path)
            manifest_files = manifest.get("files") or {}
            relative_files = list(manifest_files.keys())
            total_bytes = int(manifest.get("total_bytes", 0))
        else:
            source_root = download_dir
            manifest_files = {}
            relative_files = []
            for name in CORE_STATE_FILES:
                if os.path.isfile(os.path.join(download_dir, name)):
                    relative_files.append(name)
            ckpt_dir = os.path.join(download_dir, ckpt_ops.CHECKPOINT_DIRNAME)
            if os.path.isdir(ckpt_dir):
                for name in sorted(os.listdir(ckpt_dir)):
                    if name == ckpt_ops.BEST_NAME or (
                        name.startswith("step_") and name.endswith(".pt")
                    ) or name == ckpt_ops.LATEST_NAME:
                        relative_files.append(
                            os.path.join(ckpt_ops.CHECKPOINT_DIRNAME, name)
                        )
            # Flat uploads (no manifest) still carry checkpoint files at root.
            for name in sorted(os.listdir(download_dir)):
                if name == ckpt_ops.BEST_NAME or (
                    name.startswith("step_") and name.endswith(".pt")
                ) or name == ckpt_ops.LATEST_NAME:
                    if name not in relative_files:
                        relative_files.append(name)
            total_bytes = sum(
                os.path.getsize(os.path.join(source_root, rel))
                for rel in relative_files
                if os.path.isfile(os.path.join(source_root, rel))
            )
        if total_bytes >= max_bytes:
            raise StateSizeError(
                f"downloaded state {total_bytes:,} bytes exceeds "
                f"{max_bytes:,} byte limit"
            )
        dest_dir = storage.run_state_dir(state_root, run_name)
        os.makedirs(dest_dir, exist_ok=True)
        copied: list[str] = []
        for name in relative_files:
            meta = manifest_files.get(name) or {}
            orig_rel = meta.get("rel") or name
            if not orig_rel.startswith(ckpt_ops.CHECKPOINT_DIRNAME) and os.path.basename(
                name
            ) in {
                ckpt_ops.BEST_NAME,
                ckpt_ops.LATEST_NAME,
            } or (name.startswith("step_") and name.endswith(".pt")):
                orig_rel = os.path.join(ckpt_ops.CHECKPOINT_DIRNAME, name)
            src = os.path.join(source_root, name)
            if not os.path.isfile(src):
                continue
            dst = os.path.join(dest_dir, orig_rel)
            atomic_copy_file(src, dst)
            copied.append(orig_rel)
        if manifest_path is not None:
            atomic_copy_file(
                manifest_path, os.path.join(dest_dir, STATE_MANIFEST_NAME)
            )
        checkpoint_path = None
        step = None
        ckpt_dir = os.path.join(dest_dir, ckpt_ops.CHECKPOINT_DIRNAME)
        best_candidates = [
            rel
            for rel in copied
            if rel.startswith(ckpt_ops.CHECKPOINT_DIRNAME + os.sep)
            and os.path.basename(rel).startswith("step_")
            and rel.endswith(".pt")
        ]
        if best_candidates:
            chosen = sorted(
                best_candidates, key=lambda rel: _step_from_path(rel) or -1
            )[-1]
            checkpoint_path = os.path.join(dest_dir, chosen)
            step = _step_from_path(checkpoint_path)
            if not os.path.isfile(os.path.join(ckpt_dir, ckpt_ops.LATEST_NAME)):
                ckpt_ops.update_latest(ckpt_dir, checkpoint_path, int(step or 0))
        result.update(
            {
                "status": "pulled",
                "files": sorted(copied),
                "checkpoint": checkpoint_path,
                "step": step,
                "verified": manifest_path is not None,
                "total_bytes": int(total_bytes),
            }
        )
        return result
    finally:
        shutil.rmtree(download_dir, ignore_errors=True)


def dataset_prefix_from_args(args) -> str:
    return getattr(args, "dataset_prefix", STATE_DATASET_PREFIX)