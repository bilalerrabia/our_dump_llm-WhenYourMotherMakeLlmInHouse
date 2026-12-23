"""Colab sweep launcher: run the variant table, skip completed, resume the rest.

Run specs are data: ``<model_type>:<preset>:<variant>:<seed>``.

Main runs (identical hyperparameters, data seed and token budget):
  moe:mha_ref:mha:123        -> moe_mha  (MHA reference, params matched)
  moe:gqa2_mla224:gqa:123    -> moe_gqa  (GQA n_kv=2, cache-matched to MLA)
  moe:gqa2_mla224:mla:123    -> moe_mla  (MLA rank 224, rope 32)

Optional short-budget sweep (``--include-sweep``): presets gqa1_mla96,
gqa3_mla352, gqa6_mla736, both GQA and MLA variants, plus extra seeds
(``--sweep-seeds 123,456``).

A run whose summary.json has ``status == "complete"`` (on the sync/Drive copy
or locally) is skipped; any other run is launched with ``--resume auto`` so a
rerun after a Colab disconnect resumes from the latest checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.LLM_arch.presets import CACHE_PAIRS, MHA_REFERENCE, attention_kwargs
from src import storage
from src.drive_sync import directory_bytes
from src.match_configs import match_inner_dim

DEFAULT_SEEDS = (123,)
DEFAULT_SWEEP_SEEDS = (123, 456)
MAIN_PRESET = "gqa2_mla224"
SWEEP_PRESETS = ("gqa1_mla96", "gqa3_mla352", "gqa6_mla736")
DEFAULT_TOTAL_TOKENS = 2_600_000_000
DEFAULT_SWEEP_TOTAL_TOKENS = 200_000_000
MAIN_VARIANTS = ("mha", "gqa", "mla")


def _flatten_csv(values) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def validate_sweep_presets(presets) -> list[str]:
    """Validate a subset of SWEEP_PRESETS (order preserved, duplicates dropped)."""
    chosen = _flatten_csv(presets) if presets is not None else []
    if not chosen:
        return list(SWEEP_PRESETS)
    seen: list[str] = []
    for preset in chosen:
        if preset not in SWEEP_PRESETS:
            allowed = ", ".join(SWEEP_PRESETS)
            raise ValueError(
                f"unknown sweep preset {preset!r}; choose from: {allowed}"
            )
        if preset not in seen:
            seen.append(preset)
    return seen


def apply_run_order(plan: list[dict], run_order) -> list[dict]:
    """Reorder plan entries by stated variant order or explicit run names.

    ``--run-order gqa,mla,mha`` executes all runs of each variant grouped in
    that order (stable within a variant, so seeds keep their order);
    ``--run-order <run1>,<run2>,...`` orders explicit run names. Runs are still
    launched one subprocess at a time.
    """
    tokens = _flatten_csv(run_order)
    if not tokens:
        return plan
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"duplicate entries in --run-order: {tokens}")
    present_variants = {entry["variant"] for entry in plan}
    names = {run_name(entry): entry for entry in plan}
    if all(token in MAIN_VARIANTS for token in tokens):
        missing = sorted(present_variants - set(tokens))
        if missing:
            raise ValueError(
                f"--run-order must list every variant present in the plan; "
                f"missing: {', '.join(missing)}"
            )
        rank = {variant: idx for idx, variant in enumerate(tokens)}
        return sorted(plan, key=lambda entry: rank.get(entry["variant"], len(tokens)))
    if all(token in names for token in tokens):
        missing = sorted(set(names) - set(tokens))
        if missing:
            raise ValueError(
                f"--run-order is missing runs: {', '.join(missing)}"
            )
        return [names[token] for token in tokens]
    raise ValueError(
        "--run-order entries must all be variant names (mha,gqa,mla) or all be "
        f"exact run names; got: {tokens}"
    )


def parse_spec(spec: str) -> dict:
    parts = spec.strip().split(":")
    if len(parts) != 4:
        raise ValueError(
            f"bad run spec {spec!r}; expected model_type:preset:variant:seed"
        )
    model_type, preset, variant, seed_text = parts
    if model_type not in {"dense", "moe"}:
        raise ValueError(f"unknown model_type {model_type!r} in spec {spec!r}")
    if preset not in {MHA_REFERENCE, *CACHE_PAIRS}:
        raise ValueError(f"unknown preset {preset!r} in spec {spec!r}")
    # Validates variant/preset pair.
    attention_kwargs(preset, variant)
    try:
        seed = int(seed_text)
    except ValueError as exc:
        raise ValueError(f"bad seed {seed_text!r} in spec {spec!r}") from exc
    return {
        "spec": spec,
        "model_type": model_type,
        "preset": preset,
        "variant": variant,
        "seed": seed,
    }


def main_run_specs(seeds=DEFAULT_SEEDS) -> list[str]:
    specs = []
    for seed in seeds:
        specs.extend(
            [
                f"moe:{MHA_REFERENCE}:mha:{seed}",
                f"moe:{MAIN_PRESET}:gqa:{seed}",
                f"moe:{MAIN_PRESET}:mla:{seed}",
            ]
        )
    return specs


def sweep_run_specs(
    seeds=DEFAULT_SWEEP_SEEDS, presets=SWEEP_PRESETS
) -> list[str]:
    specs = []
    for preset in presets:
        if preset not in CACHE_PAIRS:
            raise ValueError(f"unknown sweep preset {preset!r}")
        for seed in seeds:
            specs.extend(
                [
                    f"moe:{preset}:gqa:{seed}",
                    f"moe:{preset}:mla:{seed}",
                ]
            )
    return specs


def run_name(entry: dict) -> str:
    return (
        f"{entry['model_type']}_{entry['variant']}_{entry['preset']}"
        f"_s{entry['seed']}"
    )


def _read_json(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def is_run_complete(run_dir: str | None, sync_dir: str | None) -> bool:
    """True when a valid summary says the run finished (sync or local)."""
    for folder in (sync_dir, run_dir):
        if not folder:
            continue
        summary = _read_json(Path(folder) / "summary.json")
        if summary and summary.get("status") == "complete":
            return True
    return False


def _resolve_inner_dim(
    entry: dict,
    *,
    matching: dict | None,
    vocab_size: int,
    target_params: int,
    expert_inner_dim: int | None,
) -> int:
    if expert_inner_dim is not None:
        return int(expert_inner_dim)
    if matching and matching.get("rows"):
        for row in matching["rows"]:
            if (
                row.get("model_type") == entry["model_type"]
                and row.get("variant") == entry["variant"]
                and row.get("preset") == entry["preset"]
            ):
                return int(row["expert_inner_dim"])
    result = match_inner_dim(
        target_params=target_params,
        vocab_size=vocab_size,
        model_type=entry["model_type"],
        variant=entry["variant"],
        preset=entry["preset"],
    )
    return int(result["expert_inner_dim"])


def build_train_command(
    entry: dict,
    config: dict,
    *,
    run_dir: str,
    sync_dir: str,
    total_tokens: int,
) -> list[str]:
    """Build the ``python -m src.train`` command for one run."""
    attn = attention_kwargs(entry["preset"], entry["variant"])
    n_experts = 4 if entry["model_type"] == "moe" else 1
    top_k = 2 if entry["model_type"] == "moe" else 1
    if config.get("tiny_experts") is not None and entry["model_type"] == "moe":
        n_experts, top_k = config["tiny_experts"]
    inner_dim = _resolve_inner_dim(
        entry,
        matching=config.get("matching"),
        vocab_size=config.get("vocab_size", 8192),
        target_params=config.get("target_params", 133_700_000),
        expert_inner_dim=config.get("expert_inner_dim"),
    )
    cmd = [
        sys.executable,
        "-m",
        "src.train",
        "--data-manifest",
        str(config["data_manifest"]),
        "--run-dir",
        run_dir,
        "--sync-dir",
        sync_dir,
        "--out",
        os.path.join(run_dir, "metrics.json"),
        "--resume",
        "auto",
        "--attn",
        attn["attn_impl"],
        "--pos",
        "rope",
        "--norm",
        "rmsnorm",
        "--drop-rate",
        "0",
        "--attn-kernel",
        "sdpa",
        "--moe-dispatch",
        "sorted",
        "--n-experts",
        str(n_experts),
        "--top-k",
        str(top_k),
        "--expert-inner-dim",
        str(inner_dim),
        "--aux-loss-coef",
        "0.01",
        "--context-length",
        str(config["context_length"]),
        "--emb-dim",
        str(config["emb_dim"]),
        "--n-heads",
        str(config["n_heads"]),
        "--n-layers",
        str(config["n_layers"]),
        "--micro-batch",
        str(config["micro_batch"]),
        "--grad-accum",
        str(config["grad_accum"]),
        "--global-batch-tokens",
        str(config["global_batch_tokens"]),
        "--total-tokens",
        str(total_tokens),
        "--lr",
        str(config["lr"]),
        "--lr-min-frac",
        str(config["lr_min_frac"]),
        "--weight-decay",
        str(config["weight_decay"]),
        "--beta1",
        "0.9",
        "--beta2",
        "0.95",
        "--grad-clip",
        "1.0",
        "--eval-every",
        str(config["eval_every"]),
        "--eval-batches",
        str(config["eval_batches"]),
        "--log-every",
        str(config["log_every"]),
        "--precision",
        str(config["precision"]),
        "--device",
        str(config["device"]),
        "--seed",
        str(entry["seed"]),
        "--data-seed",
        str(entry["seed"]),
        "--save-every-min",
        str(config["save_every_min"]),
        "--sync-keep-last",
        str(config.get("sync_keep_last", 2)),
        "--sync-max-gb",
        str(config["sync_max_gb"]),
    ]
    if config.get("warmup_steps") is not None:
        cmd += ["--warmup-steps", str(config["warmup_steps"])]
    if attn.get("n_kv_heads") is not None:
        cmd += ["--n-kv-heads", str(attn["n_kv_heads"])]
    if attn["attn_impl"] == "mla":
        rank = config.get("kv_lora_rank_override") or attn.get("kv_lora_rank")
        rope_dim = config.get("qk_rope_head_dim_override") or attn.get(
            "qk_rope_head_dim"
        )
        if rank is not None:
            cmd += ["--kv-lora-rank", str(rank)]
        if rope_dim is not None:
            cmd += ["--qk-rope-head-dim", str(rope_dim)]
    return cmd


def build_run_plan(
    *,
    runs: list[str] | None,
    seeds=DEFAULT_SEEDS,
    sweep_seeds=DEFAULT_SWEEP_SEEDS,
    sweep_presets=None,
    include_sweep: bool = False,
    total_tokens: int = DEFAULT_TOTAL_TOKENS,
    sweep_total_tokens: int = DEFAULT_SWEEP_TOTAL_TOKENS,
) -> list[dict]:
    """Expand run specs into entries with their token budget."""
    presets = validate_sweep_presets(sweep_presets)
    plan: list[dict] = []
    if runs:
        for spec in runs:
            entry = parse_spec(spec)
            entry["total_tokens"] = int(total_tokens)
            plan.append(entry)
        return plan
    for spec in main_run_specs(seeds):
        entry = parse_spec(spec)
        entry["total_tokens"] = int(total_tokens)
        plan.append(entry)
    if include_sweep:
        for spec in sweep_run_specs(sweep_seeds, presets=presets):
            entry = parse_spec(spec)
            entry["total_tokens"] = int(sweep_total_tokens)
            plan.append(entry)
    return plan


def _manifest_vocab(manifest_path: str) -> int:
    data = _read_json(Path(manifest_path)) or {}
    return int(data.get("vocab_size", 8192))


def resolve_sweep_paths(args) -> dict:
    """Resolve work/state roots and the data manifest via ``--state-root``.

    ``--drive-root`` remains accepted as a legacy alias for ``--state-root``.
    On Kaggle the state root defaults to ``/kaggle/working/state`` and the
    data manifest is discovered under ``/kaggle/input``.
    """
    resolved = storage.resolve_storage(
        state_root=args.state_root,
        drive_root=args.drive_root,
        work_root=args.work_dir,
    )
    data_manifest = args.data_manifest or storage.find_data_manifest(resolved)
    if not data_manifest:
        data_manifest = "/content/data/manifest.json"
    return {
        "backend": resolved.backend,
        "work_dir": str(resolved.work_root),
        "state_root": str(resolved.state_root),
        "data_manifest": data_manifest,
        "manifest_from_storage": args.data_manifest is None,
    }


def config_from_args(args, matching: dict | None = None) -> dict:
    """Build the run config dict used by :func:`build_train_command`."""
    return {
        "data_manifest": args.data_manifest,
        "matching": matching,
        "vocab_size": args.vocab_size or _manifest_vocab(args.data_manifest),
        "target_params": args.target_params,
        "expert_inner_dim": args.expert_inner_dim,
        "tiny_experts": (
            (args.tiny_experts[0], args.tiny_experts[1])
            if args.tiny_experts
            else None
        ),
        "context_length": args.context_length,
        "emb_dim": args.emb_dim,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "global_batch_tokens": args.global_batch_tokens,
        "lr": args.lr,
        "lr_min_frac": args.lr_min_frac,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "eval_every": args.eval_every,
        "eval_batches": args.eval_batches,
        "log_every": args.log_every,
        "precision": args.precision,
        "device": args.device,
        "save_every_min": args.save_every_min,
        "sync_keep_last": args.sync_keep_last,
        "sync_max_gb": args.sync_max_gb,
        "kv_lora_rank_override": args.kv_lora_rank_override,
        "qk_rope_head_dim_override": args.qk_rope_head_dim_override,
    }


def sweep(args: argparse.Namespace) -> dict:
    paths = resolve_sweep_paths(args)
    args.data_manifest = paths["data_manifest"]
    work_dir = Path(paths["work_dir"])
    runs_root = work_dir / "runs"
    sync_root = Path(paths["state_root"]) / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    sync_root.mkdir(parents=True, exist_ok=True)

    matching = None
    if args.matching_json and Path(args.matching_json).is_file():
        matching = _read_json(Path(args.matching_json))
    config = config_from_args(args, matching)
    runs_list = (
        [s for s in args.runs.split(",") if s.strip()] if args.runs else None
    )
    plan = build_run_plan(
        runs=runs_list,
        seeds=args.seeds,
        sweep_seeds=args.sweep_seeds,
        sweep_presets=args.sweep_presets,
        include_sweep=args.include_sweep,
        total_tokens=args.total_tokens,
        sweep_total_tokens=args.sweep_total_tokens,
    )
    plan = apply_run_order(plan, args.run_order)
    results = []
    for entry in plan:
        name = run_name(entry)
        run_dir = str(runs_root / name)
        sync_dir = str(sync_root / name)
        if is_run_complete(run_dir, sync_dir):
            results.append(
                {
                    "run": name,
                    "spec": entry["spec"],
                    "status": "skipped_complete",
                    "run_dir": run_dir,
                    "sync_dir": sync_dir,
                }
            )
            print(f"[skip] {name}: summary status complete")
            continue
        cmd = build_train_command(
            entry,
            config,
            run_dir=run_dir,
            sync_dir=sync_dir,
            total_tokens=entry["total_tokens"],
        )
        if args.dry_run:
            print(" ".join(cmd))
            results.append(
                {
                    "run": name,
                    "spec": entry["spec"],
                    "status": "dry_run",
                    "command": cmd,
                    "run_dir": run_dir,
                    "sync_dir": sync_dir,
                }
            )
            continue
        print(f"[run] {name}: resume auto -> {run_dir} (sync {sync_dir})")
        proc = subprocess.run(cmd, cwd=str(ROOT))
        status = "complete" if proc.returncode == 0 else "failed"
        results.append(
            {
                "run": name,
                "spec": entry["spec"],
                "status": status,
                "returncode": proc.returncode,
                "command": cmd,
                "run_dir": run_dir,
                "sync_dir": sync_dir,
            }
        )
        if status == "failed":
            break
    drive_bytes: dict[str, int] = {}
    for row in results:
        used = directory_bytes(row["sync_dir"])
        row["drive_bytes"] = used
        drive_bytes[row["run"]] = used
        print(
            f"[drive] {row['run']}: {used:,} bytes "
            f"({used / 1024**3:.3f} GiB) in {row['sync_dir']}"
        )
    total_drive_bytes = int(sum(drive_bytes.values()))
    print(
        f"[drive] total: {total_drive_bytes:,} bytes "
        f"({total_drive_bytes / 1024**3:.3f} GiB)"
    )
    payload = {
        "runs": results,
        "total_tokens": args.total_tokens,
        "run_order": _flatten_csv(args.run_order) or None,
        "sweep_presets": validate_sweep_presets(args.sweep_presets),
        "sweep_seeds": list(args.sweep_seeds),
        "drive_bytes": {"runs": drive_bytes, "total_bytes": total_drive_bytes},
    }
    out_path = work_dir / "sweep_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, out_path)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        default=None,
        help="comma-separated model_type:preset:variant:seed specs (default: main runs)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--sweep-seeds", type=int, nargs="+", default=list(DEFAULT_SWEEP_SEEDS)
    )
    parser.add_argument(
        "--sweep-presets",
        nargs="+",
        default=None,
        metavar="PRESET",
        help=(
            "subset of short-budget sweep presets: "
            + ", ".join(SWEEP_PRESETS)
            + " (comma-separated or space-separated; default all)"
        ),
    )
    parser.add_argument(
        "--run-order",
        default=None,
        help=(
            "comma-separated execution order: variant names (e.g. mha,gqa,mla) "
            "or exact run names; runs still execute one at a time"
        ),
    )
    parser.add_argument("--include-sweep", action="store_true")
    parser.add_argument(
        "--state-root",
        default=None,
        help="persistent state root (default: Kaggle /kaggle/working/state, Colab Drive, ./state)",
    )
    parser.add_argument(
        "--drive-root",
        default=None,
        help="legacy alias for --state-root",
    )
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--data-manifest", default=None)
    parser.add_argument("--matching-json", default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--target-params", type=int, default=133_700_000)
    parser.add_argument("--expert-inner-dim", type=int, default=None)
    parser.add_argument("--total-tokens", type=int, default=DEFAULT_TOTAL_TOKENS)
    parser.add_argument(
        "--sweep-total-tokens", type=int, default=DEFAULT_SWEEP_TOTAL_TOKENS
    )
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=21)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--global-batch-tokens", type=int, default=131072)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min-frac", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-every-min", type=float, default=10.0)
    parser.add_argument("--sync-keep-last", type=int, default=2)
    parser.add_argument("--sync-max-gb", type=float, default=3.7)
    parser.add_argument("--kv-lora-rank-override", type=int, default=None)
    parser.add_argument("--qk-rope-head-dim-override", type=int, default=None)
    parser.add_argument(
        "--tiny-experts",
        type=int,
        nargs=2,
        default=None,
        metavar=("N_EXPERTS", "TOP_K"),
        help="override experts/top_k for CPU dry runs",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    return sweep(parse_args(argv))


if __name__ == "__main__":
    main()