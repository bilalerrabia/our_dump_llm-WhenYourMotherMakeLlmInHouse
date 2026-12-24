"""Upload the prepared Stage 6 data chunk (chunk_000) as a Kaggle Dataset.

Stages ``manifest.json`` + every train/val shard from ``--chunk-dir`` (default
for chunk_000 is ~1.3 GB) and uploads it as a Kaggle Dataset. The notebook then
reads the shards straight from ``/kaggle/input/<slug>/manifest.json`` (no copy
step; the loader memmaps the input mount read-only).

Example:
    python kaggle_tools/upload_data.py --chunk-dir data/chunk_000 \
        --dataset-name our-llm-data-chunk-000
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import storage
from src.kaggle_state import (
    KAGGLE_STATE_MAX_BYTES,
    KaggleStateError,
    create_or_update_dataset,
    get_kaggle_api,
    resolve_username,
    slugify,
    write_dataset_metadata,
)
from src.sharded_data import ShardManifest

DEFAULT_DATASET_NAME = "our-llm-data-chunk-000"


def _collect_chunk_files(manifest: ShardManifest) -> list[str]:
    rels: list[str] = ["manifest.json"]
    for split in ("train", "val"):
        for entry in manifest.shard_entries(split):
            rel = os.path.relpath(
                os.path.join(manifest.base_dir, entry["path"]), manifest.base_dir
            )
            if rel not in rels:
                rels.append(rel)
    return rels


def upload_chunk_dataset(
    chunk_dir: str,
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    username: str | None = None,
    api=None,
    state_root: str | None = None,
    verify: bool = True,
    private: bool = True,
    max_bytes: int = KAGGLE_STATE_MAX_BYTES,
    keep_stage: bool = False,
) -> dict:
    """Upload a prepared chunk directory as a (private) Kaggle Dataset."""
    chunk_dir = os.path.abspath(os.path.expanduser(chunk_dir))
    manifest_path = os.path.join(chunk_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise KaggleStateError(f"no manifest.json in {chunk_dir}")
    manifest = ShardManifest.from_file(manifest_path, verify=verify)
    relative_files = _collect_chunk_files(manifest)
    total_bytes = 0
    for rel in relative_files:
        path = os.path.join(chunk_dir, rel)
        if not os.path.isfile(path):
            raise KaggleStateError(f"chunk file missing: {path}")
        total_bytes += os.path.getsize(path)
    if total_bytes >= max_bytes:
        raise KaggleStateError(
            f"chunk is {total_bytes / 1e9:.2f} GB, over the "
            f"{max_bytes / 1e9:.2f} GB limit"
        )
    client = get_kaggle_api(api)
    user = resolve_username(client, username)
    slug = slugify(dataset_name)
    if state_root:
        stage_parent = os.path.join(
            os.path.abspath(os.path.expanduser(state_root)), ".staging"
        )
        os.makedirs(stage_parent, exist_ok=True)
    else:
        stage_parent = None
    stage_dir = tempfile.mkdtemp(prefix=f"upload-{slug[:24]}-", dir=stage_parent)
    try:
        for rel in relative_files:
            dst = os.path.join(stage_dir, rel)
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            shutil.copy2(os.path.join(chunk_dir, rel), dst)
        write_dataset_metadata(
            stage_dir,
            username=user,
            slug=slug,
            title=f"our-llm data {slug}",
            description=(
                f"Prepared Stage 6 token shards (chunk) for our-llm: "
                f"{manifest.data.get('train_tokens')} train tokens, "
                f"{manifest.data.get('val_tokens')} val tokens, "
                f"{len(manifest.shard_entries('train'))} train shards."
            ),
            private=private,
        )
        created = create_or_update_dataset(
            client,
            stage_dir,
            username=user,
            slug=slug,
            version_notes=f"chunk upload ({total_bytes / 1e9:.2f} GB)",
            private=private,
        )
        return {
            "dataset": created["dataset"],
            "url": created["url"],
            "created": created["created"],
            "input_manifest": f"/kaggle/input/{slug}/manifest.json",
            "files": relative_files,
            "total_bytes": int(total_bytes),
            "train_tokens": manifest.data.get("train_tokens"),
            "val_tokens": manifest.data.get("val_tokens"),
        }
    finally:
        if not keep_stage:
            shutil.rmtree(stage_dir, ignore_errors=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-dir", required=True, help="dir with manifest.json + shards")
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--username", default=None)
    parser.add_argument("--state-root", default=None)
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="verify shard sizes/sha256 against manifest.json before upload",
    )
    parser.add_argument("--max-bytes", type=int, default=KAGGLE_STATE_MAX_BYTES)
    parser.add_argument("--keep-stage", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    state_root = args.state_root
    if state_root is None:
        resolved = storage.resolve_storage()
        state_root = resolved.state_root if resolved.is_kaggle else None
    result = upload_chunk_dataset(
        args.chunk_dir,
        dataset_name=args.dataset_name,
        username=args.username,
        state_root=state_root,
        verify=args.verify,
        max_bytes=args.max_bytes,
        keep_stage=args.keep_stage,
    )
    action = "created" if result["created"] else "updated version of"
    print(
        f"[upload-data] {action} {result['dataset']} "
        f"({len(result['files'])} files, {result['total_bytes'] / 1e9:.2f} GB, "
        f"train tokens {result['train_tokens']:,}) -> {result['url']}"
    )
    print(f"[upload-data] notebook input manifest: {result['input_manifest']}")
    return result


if __name__ == "__main__":
    try:
        main()
    except KaggleStateError as exc:
        print(f"[upload-data] error: {exc}", file=sys.stderr)
        raise SystemExit(1)