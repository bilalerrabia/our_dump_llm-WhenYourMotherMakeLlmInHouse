"""Push one run's training state to a private Kaggle Dataset.

Uploads one full checkpoint, ``best.pt``, ``metrics.jsonl``, ``summary.json``,
``train.log`` (plus ``latest.json``/``sync_state.json``) using the Kaggle API.
Credentials come from the environment, Kaggle Secrets (``KAGGLE_USERNAME`` /
``KAGGLE_KEY`` or ``KAGGLE_API_TOKEN``), or ``~/.kaggle/kaggle.json``. The
snapshot is rejected when it is >= 19 GB.

Examples:
    python kaggle_tools/push_state.py --run moe_mla_gqa2_mla224_s123
    python kaggle_tools/push_state.py --run NAME --state-root /kaggle/working/state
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
    STATE_DATASET_PREFIX,
    KaggleStateError,
    push_state,
    stage_run_state,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run name (dir under <state-root>/runs)")
    parser.add_argument("--state-root", default=None)
    parser.add_argument("--dataset-name", default=None, help="override dataset slug")
    parser.add_argument("--dataset-prefix", default=STATE_DATASET_PREFIX)
    parser.add_argument("--username", default=None)
    parser.add_argument("--version-notes", default=None)
    parser.add_argument("--max-bytes", type=int, default=KAGGLE_STATE_MAX_BYTES)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="stage and size-check the snapshot without touching the Kaggle API",
    )
    parser.add_argument("--keep-stage", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    resolved = storage.resolve_storage(state_root=args.state_root)
    state_root = resolved.state_root
    if args.dry_run:
        os.makedirs(state_root, exist_ok=True)
        stage_parent = os.path.join(state_root, ".staging")
        os.makedirs(stage_parent, exist_ok=True)
        stage_dir = tempfile.mkdtemp(prefix="push-dry-", dir=stage_parent)
        try:
            staged = stage_run_state(
                state_root, args.run, stage_dir, max_bytes=args.max_bytes
            )
            manifest = staged["manifest"]
            print(
                f"[push] dry-run {args.run}: step {manifest.get('step')} "
                f"files {len(manifest['files'])} "
                f"total {manifest['total_bytes'] / 1e9:.3f} GB "
                f"(< {args.max_bytes / 1e9:.2f} GB limit)"
            )
            for rel, meta in sorted(manifest["files"].items()):
                print(f"  {rel} {meta['size']:,} bytes")
            return {"dry_run": True, "manifest": manifest}
        finally:
            if not args.keep_stage:
                shutil.rmtree(stage_dir, ignore_errors=True)
    result = push_state(
        state_root,
        args.run,
        dataset_name=args.dataset_name,
        dataset_prefix=args.dataset_prefix,
        username=args.username,
        version_notes=args.version_notes,
        max_bytes=args.max_bytes,
        keep_stage=args.keep_stage,
    )
    action = "created" if result["created"] else "updated version of"
    print(
        f"[push] {args.run}: {action} {result['dataset']} "
        f"({len(result['files'])} files, {result['total_bytes'] / 1e9:.3f} GB, "
        f"step {result['step']}) -> {result['url']}"
    )
    return result


if __name__ == "__main__":
    try:
        main()
    except KaggleStateError as exc:
        print(f"[push] error: {exc}", file=sys.stderr)
        raise SystemExit(1)