"""Status/ETA reader for a training run directory.

Reads <run_dir>/metrics.jsonl, summary.json and checkpoints to print the latest
eval fields, best/last val loss, rolling tokens/s (excluding eval), ETA for the
remaining tokens, last checkpoint age, GPU peak memory and next eval step.

CLI:
    python -m src.status --run-dir results/runs/default
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import checkpoint as ckpt_ops
from src.logging_utils import read_jsonl


def compute_eta(remaining_tokens: float, tokens_per_s: float) -> float | None:
    """ETA in seconds from remaining tokens and rolling tokens/s."""
    if tokens_per_s is None or tokens_per_s <= 0 or remaining_tokens <= 0:
        return None
    return float(remaining_tokens) / float(tokens_per_s)


def rolling_tokens_per_s(records: list[dict], window: int = 5) -> float | None:
    """Weighted rolling tokens/s over the last ``window`` eval intervals.

    Each eval record's ``tokens_per_s`` is interval training tokens / interval
    training wall time (eval excluded). Interval tokens are derived from
    consecutive ``tokens_seen`` values.
    """
    evals = [r for r in records if r.get("type") == "eval" and r.get("tokens_per_s")]
    if not evals:
        return None
    recent = evals[-max(1, int(window)) :]
    # Recover interval token counts using the eval row before the window.
    evals_all = [r for r in records if r.get("type") == "eval"]
    index_by_id = {id(r): i for i, r in enumerate(evals_all)}
    total_tokens = 0.0
    total_time = 0.0
    for row in recent:
        idx = index_by_id[id(row)]
        prev_tokens = evals_all[idx - 1].get("tokens_seen", 0) if idx > 0 else 0
        interval_tokens = max(0.0, float(row.get("tokens_seen", 0)) - prev_tokens)
        if interval_tokens <= 0:
            continue
        total_tokens += interval_tokens
        total_time += interval_tokens / float(row["tokens_per_s"])
    if total_time <= 0:
        return float(recent[-1]["tokens_per_s"])
    return total_tokens / total_time


def _parse_time(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    try:
        return float(text)
    except ValueError:
        pass
    try:
        from datetime import datetime

        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def last_checkpoint_info(run_dir: str) -> dict:
    path = None
    ckpt_dir = ckpt_ops.resolve_ckpt_dir(run_dir)
    try:
        path = ckpt_ops.find_latest(run_dir)
    except Exception:
        path = None
    if path is None:
        pointer = os.path.join(ckpt_dir, ckpt_ops.LATEST_NAME)
        if os.path.isfile(pointer):
            try:
                rel = json.load(open(pointer))["path"]
                candidate = os.path.join(ckpt_dir, rel)
                if os.path.isfile(candidate):
                    path = candidate
            except Exception:
                pass
    if path is None:
        best = os.path.join(ckpt_dir, ckpt_ops.BEST_NAME)
        if os.path.isfile(best):
            path = best
    if path is None:
        return {
            "path": None,
            "age_s": None,
            "step": None,
            "mtime": None,
            "time": None,
        }
    mtime = os.path.getmtime(path)
    age = max(0.0, time.time() - mtime)
    from datetime import datetime, timezone

    time_text = datetime.fromtimestamp(mtime, timezone.utc).isoformat(
        timespec="seconds"
    )
    step = None
    base = os.path.basename(path)
    if base.startswith("step_") and base.endswith(".pt"):
        try:
            step = int(base[5:-3])
        except ValueError:
            step = None
    return {
        "path": path,
        "age_s": age,
        "step": step,
        "mtime": mtime,
        "time": time_text,
    }


def build_status(
    run_dir: str,
    *,
    rolling_window: int = 5,
    total_tokens: int | None = None,
) -> dict:
    run_dir = os.path.abspath(run_dir)
    summary = None
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as handle:
                summary = json.load(handle)
        except Exception:
            summary = None
    records = []
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if os.path.isfile(metrics_path):
        try:
            records = read_jsonl(metrics_path)
        except Exception:
            records = []
    evals = [r for r in records if r.get("type") == "eval"]
    trains = [r for r in records if r.get("type") == "train"]
    latest_eval = evals[-1] if evals else None
    latest_any = records[-1] if records else None
    tokens_seen = None
    if latest_eval is not None:
        tokens_seen = latest_eval.get("tokens_seen")
    if tokens_seen is None and summary is not None:
        tokens_seen = summary.get("tokens_seen")
    if tokens_seen is None and trains:
        tokens_seen = trains[-1].get("tokens_seen")
    tokens_seen = int(tokens_seen or 0)

    planned = None
    if summary is not None:
        planned = summary.get("planned_tokens")
        if planned is None and summary.get("total_steps_scheduled") is not None:
            cfg_vocab = None
            try:
                steps_total = int(summary["total_steps_scheduled"])
                micro = int(summary.get("micro_batch", summary.get("config", {}).get("micro_batch", 1)))
                accum = int(summary.get("grad_accum", 1))
                ctx = int(summary.get("config", {}).get("context_length", 0))
                planned = steps_total * micro * accum * ctx
            except Exception:
                planned = None
    if total_tokens is None:
        total_tokens = planned
    remaining = max(0, int(total_tokens) - tokens_seen) if total_tokens else None
    percent_done = None
    if total_tokens:
        percent_done = round(
            min(100.0, max(0.0, 100.0 * tokens_seen / float(total_tokens))), 2
        )
    rolling = rolling_tokens_per_s(records, rolling_window)
    eta_s = compute_eta(remaining, rolling) if remaining is not None else None
    val_losses = [r.get("val_loss") for r in evals if r.get("val_loss") is not None]
    best_val = min(val_losses) if val_losses else None
    last_val = val_losses[-1] if val_losses else None
    if last_val is None and summary is not None:
        last_val = summary.get("final_val_loss")
    ckpt_info = last_checkpoint_info(run_dir)
    eval_every = None
    if summary is not None:
        eval_every = summary.get("eval_every")
    last_step = None
    if latest_eval is not None:
        last_step = latest_eval.get("step")
    elif summary is not None:
        last_step = summary.get("steps")
    next_eval_step = None
    if eval_every and last_step is not None and int(eval_every) > 0:
        next_eval_step = (int(last_step) // int(eval_every) + 1) * int(eval_every)
    status = summary.get("status") if summary else ("running" if records else "unknown")
    return {
        "run_dir": run_dir,
        "status": status,
        "step": last_step,
        "tokens_seen": tokens_seen,
        "total_tokens": int(total_tokens) if total_tokens else None,
        "remaining_tokens": remaining,
        "percent_done": percent_done,
        "rolling_tokens_per_s": rolling,
        "eta_s": eta_s,
        "best_val_loss": best_val,
        "last_val_loss": last_val,
        "latest_eval": latest_eval,
        "latest_record": latest_any,
        "last_checkpoint": ckpt_info,
        "peak_memory_allocated_bytes": (
            latest_eval.get("peak_memory_allocated_bytes") if latest_eval else None
        ),
        "peak_memory_reserved_bytes": (
            latest_eval.get("peak_memory_reserved_bytes") if latest_eval else None
        ),
        "next_eval_step": next_eval_step,
        "eval_every": eval_every,
    }


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_status(info: dict) -> str:
    percent = info.get("percent_done")
    percent_text = "--" if percent is None else f"{percent:.2f}%"
    total_tokens = info.get("total_tokens")
    tokens_text = f"{info['tokens_seen']:,}"
    if total_tokens:
        tokens_text += f" / {int(total_tokens):,}"
    checkpoint = info["last_checkpoint"]
    checkpoint_time = checkpoint.get("time") or "--"
    lines = [
        f"run: {info['run_dir']}",
        f"status: {info['status']} | step: {info['step']} | "
        f"percent done: {percent_text}",
        f"tokens seen: {tokens_text}",
        f"best val loss: {info['best_val_loss']} | "
        f"last val loss: {info['last_val_loss']}",
        f"rolling tokens/s (eval excluded): {info['rolling_tokens_per_s']}",
        f"ETA: {_fmt_duration(info['eta_s'])} "
        f"(remaining {info['remaining_tokens']} tokens)",
        f"last checkpoint time: {checkpoint_time} | path: {checkpoint['path']} "
        f"(step {checkpoint['step']}, age {checkpoint['age_s']}s)",
        f"peak GPU memory allocated/reserved: "
        f"{info['peak_memory_allocated_bytes']} / {info['peak_memory_reserved_bytes']}",
        f"next eval step: {info['next_eval_step']} (eval_every={info['eval_every']})",
    ]
    latest = info["latest_eval"]
    if latest:
        lines.append(
            "latest eval: "
            + ", ".join(
                f"{key}={latest.get(key)}"
                for key in (
                    "step",
                    "train_loss",
                    "val_loss",
                    "val_ppl",
                    "lr",
                    "grad_norm",
                    "step_time_s",
                    "tokens_per_s",
                    "eval_time_s",
                    "overflow_count",
                )
            )
        )
        if latest.get("expert_stats"):
            lines.append(f"expert_stats layers: {len(latest['expert_stats'])}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/runs/default")
    parser.add_argument("--rolling-window", type=int, default=5)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    info = build_status(
        args.run_dir,
        rolling_window=args.rolling_window,
        total_tokens=args.total_tokens,
    )
    if args.json:
        print(json.dumps(info, indent=2, default=str))
    else:
        print(format_status(info))
    return info


if __name__ == "__main__":
    main()