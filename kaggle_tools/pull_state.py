"""Download a run's state Kaggle Dataset into ``<state-root>/runs/<run>``.

Restores the newest full checkpoint (with ``latest.json``), ``best.pt``,
``metrics.jsonl``, ``summary.json`` and ``train.log`` so ``--resume auto`` can
continue on a fresh session. Files are verified against ``state_manifest.json``.
``--missing-ok`` makes an absent dataset a no-op (idempotent notebook pull).

Examples:
    python kaggle_tools/pull_state.py --run moe_mla_gqa2_mla224_s123 --missing-ok
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import storage
from src.kaggle_state import (
    KAGGLE_STATE_MAX_BYTES,
    STATE_DATASET_PREFIX,
    KaggleStateError,
    StateNotFoundError,
    pull_state,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run name to restore")
    parser.add_argument("--state-root", default=None)
    parser.add_argument("--dataset-name", default=None, help="override dataset slug")
    parser.add_argument("--dataset-prefix", default=STATE_DATASET_PREFIX)
    parser.add_argument("--username", default=None)
    parser.add_argument("--max-bytes", type=int, default=KAGGLE_STATE_MAX_BYTES)
    parser.add_argument(
        "--missing-ok",
        action="store_true",
        help="exit 0 without error when the dataset does not exist yet",
    )
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    resolved = storage.resolve_storage(state_root=args.state_root)
    result = pull_state(
        resolved.state_root,
        args.run,
        dataset_name=args.dataset_name,
        dataset_prefix=args.dataset_prefix,
        username=args.username,
        max_bytes=args.max_bytes,
        missing_ok=args.missing_ok,
    )
    if result["status"] == "missing":
        print(f"[pull] {args.run}: no state dataset at {result['dataset']}; skipping")
    else:
        print(
            f"[pull] {args.run}: restored {len(result['files'])} files "
            f"({result.get('total_bytes', 0) / 1e9:.3f} GB) from "
            f"{result['dataset']} | step {result['step']} "
            f"| verified={result['verified']}"
        )
    return result


if __name__ == "__main__":
    try:
        main()
    except StateNotFoundError as exc:
        print(f"[pull] error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except KaggleStateError as exc:
        print(f"[pull] error: {exc}", file=sys.stderr)
        raise SystemExit(1)