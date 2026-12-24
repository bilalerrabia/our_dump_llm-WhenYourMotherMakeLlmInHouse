"""Run two independent training runs in parallel, one per GPU (Kaggle T4 x2).

Two modes build the pair:

* ``--specs SPEC_A SPEC_B`` -- two sweep specs (``model_type:preset:variant:seed``)
  expanded with ``colab.sweep`` helpers; extra sweep defaults come from
  ``--sweep-flags`` (shell-quoted copy of sweep CLI flags, minus run-selection).
* ``--config PAIR.json`` -- explicit ``{"runs": [{"name": ..., "args": [...]}], ...}``
  for arbitrary commands (used by tests and custom runs).

Each child gets its own run dir (``<work>/runs/<name>``), its own persistent
state dir (``<state-root>/runs/<name>``), its own ``train.log``, its own GPU via
``CUDA_VISIBLE_DEVICES=0/1`` and the same ``--max-wallclock-min``. Both children
log straight to files (no in-memory pipe buffering), use the read-only memmap
shard loader and small-memory env settings (``MALLOC_ARENA_MAX=2``,
``OMP_NUM_THREADS=2``, expandable CUDA segments, periodic ``malloc_trim`` in
``src.train``). If either child exits non-zero the pair reports the error and
exits non-zero; a clean exit 0 (including a wall-clock/signal pause) is success.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab import sweep as sweep_mod
from src import storage
from src.data_format import atomic_write_json

DEFAULT_MAX_WALLCLOCK_MIN = 690.0  # leaves ~30 min of a 12 h session to push state
MEMORY_ENV = {
    "PYTHONUNBUFFERED": "1",
    "MALLOC_ARENA_MAX": "2",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def _read_json(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _finalize_job(
    index: int,
    name: str,
    run_dir: str,
    sync_dir: str,
    command: list[str],
    extra_args: list[str],
    max_wallclock_min: float | None,
) -> dict:
    cmd = list(command) + list(extra_args)
    if "--resume" not in cmd:
        cmd += ["--resume", "auto"]
    if max_wallclock_min is not None:
        cmd += ["--max-wallclock-min", str(max_wallclock_min)]
    for flag in ("--run-dir", "--sync-dir"):
        if flag in cmd:
            continue
        cmd += [flag, run_dir if flag == "--run-dir" else sync_dir]
    return {
        "name": name,
        "gpu": int(index),
        "run_dir": run_dir,
        "sync_dir": sync_dir,
        "log_file": os.path.join(sync_dir, "train.log"),
        "command": cmd,
        "max_wallclock_min": max_wallclock_min,
        "env": {"CUDA_VISIBLE_DEVICES": str(index)},
    }


def _jobs_from_specs(args, resolved: storage.StorageConfig) -> list[dict]:
    if not args.specs or len(args.specs) != 2:
        raise ValueError("--specs needs exactly two run specs (one per GPU)")
    sweep_argv = shlex.split(args.sweep_flags or "")
    if args.data_manifest:
        sweep_argv += ["--data-manifest", args.data_manifest]
    if args.total_tokens is not None:
        sweep_argv += ["--total-tokens", str(args.total_tokens)]
    if args.matching_json:
        sweep_argv += ["--matching-json", args.matching_json]
    sweep_args = sweep_mod.parse_args(sweep_argv)
    if not sweep_args.data_manifest:
        sweep_args.data_manifest = resolved.data_manifest
    if not sweep_args.data_manifest:
        raise ValueError(
            "no data manifest: pass --data-manifest/--sweep-flags or attach "
            "the chunk dataset under /kaggle/input"
        )
    matching = None
    if sweep_args.matching_json and Path(sweep_args.matching_json).is_file():
        matching = _read_json(Path(sweep_args.matching_json))
    config = sweep_mod.config_from_args(sweep_args, matching)
    plan = sweep_mod.build_run_plan(
        runs=list(args.specs), total_tokens=sweep_args.total_tokens
    )
    common = shlex.split(args.common or "")
    wallclock = (
        args.max_wallclock_min
        if args.max_wallclock_min is not None
        else DEFAULT_MAX_WALLCLOCK_MIN
    )
    jobs: list[dict] = []
    for index, entry in enumerate(plan):
        name = sweep_mod.run_name(entry)
        run_dir = os.path.join(resolved.work_root, "runs", name)
        sync_dir = os.path.join(resolved.state_root, "runs", name)
        cmd = sweep_mod.build_train_command(
            entry,
            config,
            run_dir=run_dir,
            sync_dir=sync_dir,
            total_tokens=entry["total_tokens"],
        )
        if len(cmd) >= 2 and cmd[1] == "-m":
            cmd = [cmd[0], "-u", *cmd[1:]]
        jobs.append(
            _finalize_job(
                index, name, run_dir, sync_dir, cmd, common, wallclock
            )
        )
    return jobs


def _jobs_from_config(args, resolved: storage.StorageConfig) -> list[dict]:
    with open(args.config, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        runs = payload
        payload_common: list[str] = []
        payload_wallclock = None
    elif isinstance(payload, dict):
        runs = payload.get("runs") or []
        payload_common = list(payload.get("common_args") or [])
        payload_wallclock = payload.get("max_wallclock_min")
    else:
        raise ValueError(f"unsupported --config JSON shape in {args.config}")
    if len(runs) != 2:
        raise ValueError("--config must define exactly two runs (one per GPU)")
    max_wallclock = (
        args.max_wallclock_min
        if args.max_wallclock_min is not None
        else (
            payload_wallclock
            if payload_wallclock is not None
            else DEFAULT_MAX_WALLCLOCK_MIN
        )
    )
    common = payload_common + shlex.split(args.common or "")
    jobs: list[dict] = []
    for index, run in enumerate(runs):
        if not isinstance(run, dict) or not run.get("name"):
            raise ValueError("each config run needs a name and args list")
        name = str(run["name"])
        run_dir = run.get("run_dir") or os.path.join(
            resolved.work_root, "runs", name
        )
        sync_dir = run.get("sync_dir") or os.path.join(
            resolved.state_root, "runs", name
        )
        extra = list(common) + [str(a) for a in (run.get("args") or [])]
        cmd = [sys.executable, "-u", "-m", "src.train"]
        jobs.append(
            _finalize_job(
                index, name, run_dir, sync_dir, cmd, extra, max_wallclock
            )
        )
    return jobs


def build_pair_jobs(args, resolved: storage.StorageConfig | None = None) -> list[dict]:
    if resolved is None:
        resolved = storage.resolve_storage(
            state_root=args.state_root, work_root=args.work_dir
        )
    if args.config and args.specs:
        raise ValueError("pass either --specs or --config, not both")
    if args.config:
        return _jobs_from_config(args, resolved)
    return _jobs_from_specs(args, resolved)


def _read_run_status(sync_dir: str) -> str | None:
    summary = _read_json(Path(sync_dir) / "summary.json")
    return None if summary is None else summary.get("status")


def run_pair(args) -> dict:
    resolved = storage.resolve_storage(
        state_root=args.state_root, work_root=args.work_dir
    )
    jobs = build_pair_jobs(args, resolved)
    if args.dry_run:
        for job in jobs:
            print(
                f"[pair] gpu {job['gpu']} run={job['name']} "
                f"log={job['log_file']}\n  {shlex.join(job['command'])}"
            )
        return {"dry_run": True, "runs": jobs, "returncode": 0}

    started = []
    try:
        for job in jobs:
            os.makedirs(job["sync_dir"], exist_ok=True)
            header = (
                f"# pair start gpu={job['gpu']} run={job['name']} "
                f"command={shlex.join(job['command'])}\n"
            )
            log_handle = open(job["log_file"], "ab")
            log_handle.write(header.encode("utf-8"))
            log_handle.flush()
            env = os.environ.copy()
            for key, value in MEMORY_ENV.items():
                env.setdefault(key, value)
            env.update(job.get("env", {}))
            proc = subprocess.Popen(
                job["command"],
                cwd=str(ROOT),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=env,
            )
            job["pid"] = proc.pid
            started.append((job, proc, log_handle))
            print(
                f"[pair] started {job['name']} on GPU {job['gpu']} "
                f"(pid {proc.pid}) -> {job['log_file']}",
                flush=True,
            )
        results = []
        failures = []
        for job, proc, log_handle in started:
            returncode = proc.wait()
            try:
                log_handle.flush()
                os.fsync(log_handle.fileno())
            except (OSError, ValueError):
                pass
            status = _read_run_status(job["sync_dir"])
            row = {
                "name": job["name"],
                "gpu": job["gpu"],
                "pid": proc.pid,
                "returncode": int(returncode),
                "status": status,
                "run_dir": job["run_dir"],
                "sync_dir": job["sync_dir"],
                "log_file": job["log_file"],
                "command": job["command"],
            }
            results.append(row)
            if returncode == 0:
                print(
                    f"[pair] {job['name']} finished exit=0 status={status}",
                    flush=True,
                )
            else:
                failures.append(job["name"])
                print(
                    f"[error] {job['name']} exited with code {returncode}; "
                    f"see log {job['log_file']}",
                    flush=True,
                )
        payload = {
            "runs": results,
            "failures": failures,
            "returncode": 0 if not failures else 1,
            "max_wallclock_min": jobs[0].get("max_wallclock_min")
            if jobs
            else args.max_wallclock_min,
        }
        try:
            out_path = os.path.join(resolved.work_root, "pair_summary.json")
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            atomic_write_json(out_path, payload)
        except OSError:
            pass
        if failures:
            print(
                f"[pair] ERROR: {len(failures)} run(s) exited with an error: "
                + ", ".join(failures),
                flush=True,
            )
        else:
            print("[pair] both runs exited cleanly", flush=True)
        return payload
    finally:
        for _job, proc, log_handle in started:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            try:
                log_handle.close()
            except Exception:
                pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--specs",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="two sweep specs model_type:preset:variant:seed (one per GPU)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON file with two explicit runs ({'runs': [{'name', 'args'}]})",
    )
    parser.add_argument("--state-root", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--data-manifest", default=None)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--matching-json", default=None)
    parser.add_argument(
        "--sweep-flags",
        default="",
        help="shell-quoted extra flags for colab.sweep (e.g. '--precision fp16 --device cuda')",
    )
    parser.add_argument(
        "--common",
        default="",
        help="shell-quoted extra train flags appended to both runs",
    )
    parser.add_argument(
        "--max-wallclock-min",
        type=float,
        default=None,
        help=(
            "same wall-clock pause budget passed to both runs "
            f"(default {DEFAULT_MAX_WALLCLOCK_MIN:g} min)"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    return run_pair(parse_args(argv))


if __name__ == "__main__":
    result = main()
    raise SystemExit(int(result.get("returncode", 0)))