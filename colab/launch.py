"""Colab single-run launcher: resume from Drive, run foreground, log to Drive.

The launcher derives local/Drive paths from ``--run-name`` (or explicit
``--run-dir``/``--sync-dir``), looks for the latest valid checkpoint in the
Drive sync directory, and always launches ``src.train`` with ``--resume auto``.
``src.train`` restores the newer of local and Drive checkpoints (including
metrics/summary when restoring from Drive) or starts fresh when neither exists.
The training process runs in the foreground with unbuffered output, and every
line of output is also appended (and flushed) to ``train.log`` in the Drive
sync directory.

Example:
    python colab/launch.py --run-name moe_gqa_gqa2_mla224_s123 \\
        --data-manifest /content/data/manifest.json \\
        --attn gqa --n-kv-heads 2 --n-experts 4 --top-k 2 \\
        --expert-inner-dim 712 --total-tokens 2600000000 \\
        --precision fp16 --device cuda

Any arguments not recognised by this launcher are passed through to
``python -m src.train``. Re-running the exact same command continues from the
latest checkpoint instead of starting over.
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import checkpoint as ckpt_ops
from src import storage

LOG_NAME = "train.log"
DEFAULT_WORK_DIR = None  # resolved by src.storage (Colab /content/work, Kaggle, local)
DEFAULT_DRIVE_ROOT = None  # legacy default; use --state-root
_RESERVED_ARGS = {"--run-dir", "--sync-dir", "--state-root"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _checkpoint_step(path: str | None) -> int | None:
    if not path:
        return None
    base = os.path.basename(path)
    if base.startswith("step_") and base.endswith(".pt"):
        try:
            return int(base[5:-3])
        except ValueError:
            return None
    return None


def find_latest_sync_checkpoint(sync_dir: str) -> str | None:
    """Return the newest valid checkpoint in the Drive sync dir, if any."""
    if not sync_dir or not os.path.isdir(sync_dir):
        return None
    try:
        return ckpt_ops.find_latest(sync_dir)
    except Exception:
        return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Unrecognised flags are forwarded to `python -m src.train`. "
            "The launcher owns --run-dir, --sync-dir and --resume (always auto)."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="run name; derives <work-dir>/runs/<name> and <drive-root>/runs/<name>",
    )
    parser.add_argument("--run-dir", default=None, help="local run directory")
    parser.add_argument(
        "--state-root",
        default=None,
        help=(
            "persistent state root (default: Kaggle /kaggle/working/state, "
            "Colab Drive, ./state); the run syncs to <state-root>/runs/<name>"
        ),
    )
    parser.add_argument(
        "--drive-root",
        default=None,
        help="legacy alias for --state-root",
    )
    parser.add_argument("--sync-dir", default=None, help="state sync directory for the run")
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--log-file",
        default=None,
        help="Drive log path (default: <sync-dir>/train.log; appended)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved paths/command and exit without training",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args, extra = parser.parse_known_args(argv)
    if not (args.run_name or args.run_dir or args.sync_dir):
        parser.error("pass --run-name, --run-dir, or --sync-dir")
    filtered: list[str] = []
    index = 0
    while index < len(extra):
        token = extra[index]
        flag = token.split("=", 1)[0]
        if flag in _RESERVED_ARGS:
            raise ValueError(
                f"colab/launch.py manages {flag}; use --run-name/--run-dir/"
                "--sync-dir instead of forwarding it"
            )
        if flag == "--resume":
            if "=" in token:
                value = token.split("=", 1)[1]
                if value != "auto":
                    raise ValueError(
                        "colab/launch.py always resumes with --resume auto"
                    )
                index += 1
                continue
            if index + 1 < len(extra) and not extra[index + 1].startswith("--"):
                value = extra[index + 1]
                if value != "auto":
                    raise ValueError(
                        "colab/launch.py always resumes with --resume auto"
                    )
                index += 2
                continue
            index += 1
            continue
        filtered.append(token)
        index += 1
    name = args.run_name
    if not name:
        source = args.run_dir or args.sync_dir
        name = os.path.basename(os.path.normpath(source))
    resolved = storage.resolve_storage(
        state_root=args.state_root,
        drive_root=args.drive_root,
        work_root=args.work_dir,
    )
    if args.run_dir is None:
        args.run_dir = resolved.run_work_dir(name)
    if args.sync_dir is None:
        args.sync_dir = resolved.run_state_dir(name)
    if args.log_file is None:
        args.log_file = os.path.join(args.sync_dir, LOG_NAME)
    args.run_dir = os.path.abspath(os.path.expanduser(args.run_dir))
    args.sync_dir = os.path.abspath(os.path.expanduser(args.sync_dir))
    args.log_file = os.path.abspath(os.path.expanduser(args.log_file))
    args.train_args = filtered
    return args


def build_train_command(args: argparse.Namespace, *, python: str | None = None) -> list[str]:
    """Build the unbuffered ``src.train`` command (always ``--resume auto``)."""
    return [
        python or sys.executable,
        "-u",
        "-m",
        "src.train",
        "--run-dir",
        str(args.run_dir),
        "--sync-dir",
        str(args.sync_dir),
        "--resume",
        "auto",
        *list(getattr(args, "train_args", [])),
    ]


def _write_stdout(chunk: bytes) -> None:
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        buffer.write(chunk)
        buffer.flush()
    else:
        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
        sys.stdout.flush()


def _print_and_log(lines: list[str], log, *, echo: bool = True) -> None:
    for line in lines:
        payload = (line + "\n").encode("utf-8")
        log.write(payload)
        if echo:
            print(line, flush=True)
    log.flush()


def run(args: argparse.Namespace) -> dict:
    """Run training in the foreground; append output to the Drive log."""
    run_dir = args.run_dir
    sync_dir = args.sync_dir
    log_file = args.log_file
    latest = find_latest_sync_checkpoint(sync_dir)
    step = _checkpoint_step(latest)
    cmd = build_train_command(args)
    command_text = shlex.join(cmd)

    status_lines = [
        f"[launch] run_dir={run_dir} sync_dir={sync_dir}",
        (
            f"[launch] found Drive checkpoint: {latest}"
            + (f" (step {step})" if step is not None else "")
            if latest
            else "[launch] no Drive checkpoint found; starting fresh"
        ),
        f"[launch] command: {command_text}",
        f"[launch] log -> {log_file}",
    ]
    for line in status_lines:
        print(line, flush=True)
    if args.dry_run:
        return {
            "command": cmd,
            "run_dir": run_dir,
            "sync_dir": sync_dir,
            "log_file": log_file,
            "latest_checkpoint": latest,
            "returncode": 0,
            "dry_run": True,
        }

    os.makedirs(sync_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    with open(log_file, "ab") as log:
        header = [
            f"# launch {_now()} run_dir={run_dir} sync_dir={sync_dir}",
            f"# drive_checkpoint={latest if latest else 'none'}",
            f"# command={command_text}",
        ]
        _print_and_log(header + status_lines, log, echo=False)

        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=env,
        )
        try:
            assert proc.stdout is not None
            while True:
                chunk = os.read(proc.stdout.fileno(), 8192)
                if not chunk:
                    break
                log.write(chunk)
                log.flush()
                _write_stdout(chunk)
            returncode = proc.wait()
        except KeyboardInterrupt:
            # Forward Ctrl-C to the child (running in the foreground) and wait
            # briefly for it to flush/save before giving up.
            try:
                proc.send_signal(signal.SIGINT)
            except OSError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            returncode = proc.returncode if proc.returncode is not None else 130
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        footer = f"\n# launch finished returncode={returncode} at {_now()}\n"
        _print_and_log([footer.rstrip("\n")], log, echo=False)
        log.flush()
        try:
            os.fsync(log.fileno())
        except OSError:
            pass

    return {
        "command": cmd,
        "run_dir": run_dir,
        "sync_dir": sync_dir,
        "log_file": log_file,
        "latest_checkpoint": latest,
        "returncode": returncode,
    }


def main(argv: list[str] | None = None) -> dict:
    return run(parse_args(argv))


if __name__ == "__main__":
    result = main()
    raise SystemExit(int(result.get("returncode", 0)))