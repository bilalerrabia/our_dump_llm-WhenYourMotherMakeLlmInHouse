"""Delete full step checkpoints from a completed run's Drive folder.

Usage:
    python scripts/cleanup_run.py --drive-run-dir DIR [--dry-run]

Refuses unless DIR/summary.json exists and has ``status == "complete"``.
Deletes full ``step_*.pt`` checkpoints (under DIR or DIR/checkpoints) and
keeps ``best.pt``, ``summary.json``, ``metrics.jsonl``, ``latest.json`` plus
any other small metadata (e.g. ``sync_state.json``). ``--dry-run`` prints what
would be deleted and the bytes that would be freed without touching anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class CleanupRefused(ValueError):
    """Raised when a run is missing a summary or is not complete."""


def _summary_status(run_dir: Path) -> str | None:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise CleanupRefused(f"missing summary.json in {run_dir}; refusing to delete")
    try:
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except Exception as exc:
        raise CleanupRefused(
            f"unreadable summary.json in {run_dir}: {exc}; refusing to delete"
        ) from exc
    if not isinstance(summary, dict):
        raise CleanupRefused(f"invalid summary.json in {run_dir}; refusing to delete")
    return summary.get("status")


def find_step_checkpoints(run_dir: Path) -> list[Path]:
    """All full step_*.pt checkpoints under the run dir (recursive)."""
    if not run_dir.is_dir():
        return []
    return sorted(
        path
        for path in run_dir.rglob("step_*.pt")
        if path.is_file()
        and path.name.startswith("step_")
        and path.name.endswith(".pt")
        and ".tmp." not in path.name
    )


def _kept_named_files(run_dir: Path) -> list[str]:
    keep_names = {"best.pt", "summary.json", "metrics.jsonl", "latest.json"}
    return sorted(
        str(path.relative_to(run_dir))
        for path in run_dir.rglob("*")
        if path.is_file() and path.name in keep_names
    )


def cleanup_run(drive_run_dir: str | os.PathLike, *, dry_run: bool = False) -> dict:
    """Verify complete status, then (optionally only report) delete step_*.pt."""
    run_dir = Path(drive_run_dir).expanduser()
    if not run_dir.is_dir():
        raise CleanupRefused(f"not a directory: {run_dir}")
    status = _summary_status(run_dir)
    if status != "complete":
        raise CleanupRefused(
            f"run status is {status!r}, not 'complete'; refusing to delete "
            f"checkpoints in {run_dir}"
        )
    steps = find_step_checkpoints(run_dir)
    targets = []
    for path in steps:
        size = path.stat().st_size
        targets.append((path, size))
    total_bytes = int(sum(size for _, size in targets))
    kept = _kept_named_files(run_dir)
    result = {
        "run_dir": str(run_dir),
        "status": status,
        "dry_run": bool(dry_run),
        "deleted": [],
        "would_delete": [str(p.relative_to(run_dir)) for p, _ in targets],
        "freed_bytes": 0,
        "would_free_bytes": total_bytes,
        "kept": kept,
    }
    if dry_run:
        for path, size in targets:
            print(
                f"[dry-run] would delete {path.relative_to(run_dir)} "
                f"({size:,} bytes)"
            )
        print(
            f"[dry-run] would delete {len(targets)} file(s) and free "
            f"{total_bytes:,} bytes from {run_dir}"
        )
        print(
            "[dry-run] kept: best.pt, summary.json, metrics.jsonl, latest.json "
            "(and other non-step files)"
        )
        return result
    deleted = []
    freed = 0
    for path, size in targets:
        path.unlink()
        freed += size
        rel = str(path.relative_to(run_dir))
        deleted.append(rel)
        print(f"[delete] {rel} ({size:,} bytes)")
    result["deleted"] = deleted
    result["freed_bytes"] = int(freed)
    print(
        f"[cleanup] deleted {len(deleted)} file(s), freed {freed:,} bytes; kept "
        "best.pt, summary.json, metrics.jsonl, latest.json"
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-run-dir", required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print files that would be deleted and bytes freed, delete nothing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    try:
        return cleanup_run(args.drive_run_dir, dry_run=args.dry_run)
    except CleanupRefused as exc:
        print(f"[refused] {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()