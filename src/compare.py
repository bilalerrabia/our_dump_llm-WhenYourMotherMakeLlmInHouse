"""Aggregate run summaries/JSONL into a table, LaTeX and PDF figures.

Reads either new-style run directories (<results>/<run>/summary.json +
metrics.jsonl) or legacy flat results/*.json files. Produces:

  * results/summary.md         markdown table + figure index
  * results/summary.tex        LaTeX booktabs table
  * results/figures/loss_vs_cache.pdf   (or --out-pdf)
  * results/figures/loss_vs_tokens.pdf
  * results/figures/infer_speed_memory.pdf
  * results/figures/expert_load.pdf

Matplotlib only, vector PDF, colour-blind-safe Okabe-Ito palette.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.logging_utils import read_jsonl  # noqa: E402

CB_PALETTE = {
    "mha": "#000000",
    "gqa": "#0072B2",  # blue
    "mla": "#D55E00",  # vermillion
    "aux1": "#E69F00",  # orange
    "aux2": "#009E73",  # green
    "aux3": "#CC79A7",  # purple
    "gray": "#7F7F7F",
}
VARIANT_ORDER = ("mha", "gqa", "mla")
_SEED_RE = re.compile(r"_s(\d+)$")


# ---------------------------------------------------------------------------
# Legacy flat results loader (kept for backwards compatibility)
# ---------------------------------------------------------------------------
def load_rows(results_dir: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            metrics = json.load(f)
        if "config" not in metrics or "final_val_loss" not in metrics:
            continue
        cfg = metrics["config"]
        rows.append(
            {
                "run": os.path.basename(path)[:-5],
                "pos": cfg["pos_encoding"],
                "attn": cfg["attn_impl"],
                "kv": "--" if cfg["n_kv_heads"] is None else cfg["n_kv_heads"],
                "experts": cfg["n_experts"],
                "top_k": cfg["top_k"],
                "val": metrics["final_val_loss"],
                "total_m": metrics["total_params"] / 1e6,
                "active_m": metrics["active_params"] / 1e6,
                "tok_s": metrics["tokens_per_s"],
                "kv_kb": metrics["kv_cache_bytes_at_context"] / 1024,
                "steps": metrics["steps"],
            }
        )
    return rows


def format_table(rows: list[dict]) -> str:
    headers = [
        "run", "pos", "attn", "kv", "exp", "topk",
        "val", "total M", "active M", "tok/s", "KV KB", "steps",
    ]
    cells = [
        [
            r["run"], r["pos"], r["attn"], str(r["kv"]),
            str(r["experts"]), str(r["top_k"]),
            f"{r['val']:.4f}", f"{r['total_m']:.3f}", f"{r['active_m']:.3f}",
            f"{r['tok_s']:,.0f}", f"{r['kv_kb']:.0f}", str(r["steps"]),
        ]
        for r in rows
    ]
    widths = [max(len(h), *(len(row[i]) for row in cells)) for i, h in enumerate(headers)]

    def fmt(row):
        return "  ".join(value.ljust(width) for value, width in zip(row, widths))

    lines = [fmt(headers), fmt(["-" * w for w in widths])]
    lines.extend(fmt(row) for row in cells)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# New-style summary collection
# ---------------------------------------------------------------------------
def _cache_elements(cfg: dict) -> int | None:
    if cfg.get("attn_impl") == "mla":
        rank = cfg.get("kv_lora_rank") or max(1, cfg.get("emb_dim", 768) // 4)
        rope = cfg.get("qk_rope_head_dim")
        if rope is None:
            if not cfg.get("emb_dim") or not cfg.get("n_heads"):
                return None
            hd = cfg["emb_dim"] // cfg["n_heads"]
            rope = hd // 2 - (hd // 2) % 2
        return int(rank + rope)
    if not cfg.get("n_heads") or not cfg.get("emb_dim"):
        return None
    n_heads = int(cfg["n_heads"])
    n_kv = cfg.get("n_kv_heads") or (n_heads if cfg.get("attn_impl") == "mha" else max(1, n_heads // 4))
    head_dim = int(cfg["emb_dim"]) // n_heads
    return int(2 * n_kv * head_dim)


def _seed_from_name(name: str, fallback=None):
    match = _SEED_RE.search(name)
    if match:
        return int(match.group(1))
    return fallback


def _eval_rows(records: list[dict] | None) -> list[dict]:
    if not records:
        return []
    return [r for r in records if r.get("type") == "eval"]


def _entry_from_summary(name: str, summary: dict, records: list[dict] | None) -> dict:
    cfg = summary.get("config") or {}
    evals = _eval_rows(records)
    last_eval = evals[-1] if evals else {}
    final_val = summary.get("final_val_loss")
    if final_val is None:
        final_val = last_eval.get("val_loss")
    tokens_seen = summary.get("tokens_seen")
    if tokens_seen is None:
        tokens_seen = last_eval.get("tokens_seen", 0)
    tokens_per_s = summary.get("tokens_per_s")
    if tokens_per_s is None:
        elapsed = summary.get("elapsed_train_s") or 0.0
        tokens_per_s = (
            float(tokens_seen) / float(elapsed) if elapsed and elapsed > 0 else None
        )
    expert_stats = None
    for row in reversed(evals):
        if row.get("expert_stats"):
            expert_stats = row["expert_stats"]
            break
    ce = summary.get("cache_elements_per_token_per_layer")
    if ce is None:
        ce = _cache_elements(cfg)
    variant = cfg.get("attn_impl", "unknown")
    return {
        "run": name,
        "source": "summary",
        "config": cfg,
        "variant": variant,
        "model_type": "moe" if int(cfg.get("n_experts", 1)) > 1 else "dense",
        "n_experts": int(cfg.get("n_experts", 1)),
        "top_k": int(cfg.get("top_k", 1)),
        "n_kv_heads": cfg.get("n_kv_heads"),
        "kv_lora_rank": cfg.get("kv_lora_rank"),
        "qk_rope_head_dim": cfg.get("qk_rope_head_dim"),
        "seed": summary.get("seed", _seed_from_name(name)),
        "total_params": summary.get("total_params"),
        "active_params": summary.get("active_params"),
        "cache_elements": None if ce is None else int(ce),
        "final_val_loss": final_val,
        "tokens_seen": int(tokens_seen or 0),
        "planned_tokens": summary.get("planned_tokens"),
        "tokens_per_s": tokens_per_s,
        "status": summary.get("status"),
        "eval_records": evals,
        "records_present": bool(records),
        "expert_stats": expert_stats,
        "summary": summary,
    }


def _entry_from_legacy(name: str, metrics: dict) -> dict:
    cfg = metrics.get("config") or {}
    variant = cfg.get("attn_impl", "unknown")
    eval_point = {
        "type": "eval",
        "step": metrics.get("steps"),
        "tokens_seen": metrics.get("tokens_seen"),
        "val_loss": metrics.get("final_val_loss"),
    }
    curve = metrics.get("val_curve")
    evals = []
    if curve:
        for point in curve:
            evals.append(
                {
                    "type": "eval",
                    "step": point.get("step"),
                    "tokens_seen": int(
                        (point.get("step") or 0)
                        * int(metrics.get("micro_batch", 1))
                        * int(metrics.get("grad_accum", 1))
                        * int(cfg.get("context_length", 0))
                    ),
                    "val_loss": point.get("val_loss"),
                }
            )
    elif eval_point["val_loss"] is not None:
        evals = [eval_point]
    ce = _cache_elements(cfg)
    if ce is None:
        ce = metrics.get("cache_elements_per_token_per_layer")
    return {
        "run": name,
        "source": "legacy",
        "config": cfg,
        "variant": variant,
        "model_type": "moe" if int(cfg.get("n_experts", 1)) > 1 else "dense",
        "n_experts": int(cfg.get("n_experts", 1)),
        "top_k": int(cfg.get("top_k", 1)),
        "n_kv_heads": cfg.get("n_kv_heads"),
        "kv_lora_rank": cfg.get("kv_lora_rank"),
        "qk_rope_head_dim": cfg.get("qk_rope_head_dim"),
        "seed": metrics.get("seed", _seed_from_name(name)),
        "total_params": metrics.get("total_params"),
        "active_params": metrics.get("active_params"),
        "cache_elements": None if ce is None else int(ce),
        "final_val_loss": metrics.get("final_val_loss"),
        "tokens_seen": int(metrics.get("tokens_seen") or 0),
        "planned_tokens": metrics.get("planned_tokens"),
        "tokens_per_s": metrics.get("tokens_per_s"),
        "status": "complete",
        "eval_records": evals,
        "records_present": bool(evals),
        "expert_stats": None,
        "summary": metrics,
    }


def load_summaries(results_dir: str, *, steps_filter: int = 0) -> list[dict]:
    """Read run subdirectories (summary.json + metrics.jsonl) and legacy JSON."""
    results_dir = os.path.abspath(results_dir)
    entries: list[dict] = []
    if not os.path.isdir(results_dir):
        return entries
    for name in sorted(os.listdir(results_dir)):
        path = os.path.join(results_dir, name)
        if os.path.isdir(path):
            summary_path = os.path.join(path, "summary.json")
            if not os.path.isfile(summary_path):
                continue
            try:
                with open(summary_path, "r", encoding="utf-8") as handle:
                    summary = json.load(handle)
            except Exception:
                continue
            records = None
            metrics_path = os.path.join(path, "metrics.jsonl")
            if os.path.isfile(metrics_path):
                try:
                    records = read_jsonl(metrics_path)
                except Exception:
                    records = None
            entries.append(_entry_from_summary(name, summary, records))
        elif name.endswith(".json"):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    metrics = json.load(handle)
            except Exception:
                continue
            if "config" not in metrics or "final_val_loss" not in metrics:
                continue
            entries.append(_entry_from_legacy(name[:-5], metrics))
    if steps_filter:
        filtered = []
        for entry in entries:
            steps = entry["summary"].get("steps")
            if steps is None:
                steps = entry["summary"].get("total_steps_scheduled")
            if steps_filter and int(steps or -1) != int(steps_filter):
                continue
            filtered.append(entry)
        entries = filtered
    return entries


def load_infer_rows(path: str | None) -> list[dict]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        rows = payload.get("rows", payload if isinstance(payload, list) else [])
        return [row for row in rows if isinstance(row, dict)]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Markdown / LaTeX
# ---------------------------------------------------------------------------
def _fmt_num(value, spec="{:.4f}"):
    if value is None:
        return "--"
    try:
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return "--"
        return spec.format(value)
    except Exception:
        return str(value)


def _run_table_rows(entries: list[dict]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "run", "model", "attn", "seed", "total M", "active M",
        "cache elems/tok/layer", "tokens", "val loss (nats)", "tok/s", "status",
    ]
    rows = []
    ordered = sorted(
        entries,
        key=lambda e: (
            e["final_val_loss"] if e["final_val_loss"] is not None else float("inf"),
            e["run"],
        ),
    )
    for e in ordered:
        total_m = e["total_params"] / 1e6 if e["total_params"] else None
        active_m = e["active_params"] / 1e6 if e["active_params"] else None
        rows.append(
            [
                e["run"],
                e["model_type"],
                e["variant"],
                str(e["seed"]) if e["seed"] is not None else "--",
                _fmt_num(total_m, "{:.3f}"),
                _fmt_num(active_m, "{:.3f}"),
                str(e["cache_elements"]) if e["cache_elements"] is not None else "--",
                f"{e['tokens_seen']:,}",
                _fmt_num(e["final_val_loss"], "{:.4f}"),
                _fmt_num(e["tokens_per_s"], "{:,.0f}"),
                str(e["status"]),
            ]
        )
    return headers, rows


def write_markdown(path: str, entries: list[dict], figures: dict[str, str]) -> str:
    headers, rows = _run_table_rows(entries)
    lines = [
        "# Run comparison",
        "",
        "Final validation loss (cross-entropy, nats) on the fixed validation shard.",
        "KV-cache elements are per token per layer (MHA `2*n_heads*head_dim`, GQA",
        "`2*n_kv_heads*head_dim`, MLA `kv_lora_rank+qk_rope_head_dim`).",
        "Tokens/s is training tokens / training wall time (eval excluded).",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Figures", ""]
    for label, fig_path in figures.items():
        if fig_path:
            rel = os.path.relpath(fig_path, os.path.dirname(os.path.abspath(path)) or ".")
            lines.append(f"- {label}: `{rel}`")
    lines += [
        "",
        "LaTeX table: `summary.tex` (booktabs; requires \\usepackage{booktabs}).",
        "",
    ]
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return text


def _latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def write_latex(path: str, entries: list[dict]) -> str:
    headers = [
        "Run", "Model", "Attn", "Seed", "Params (M)", "Active (M)",
        "Cache elems/tok/layer", "Tokens", "Val loss (nats)", "Tok/s",
    ]
    _, rows = _run_table_rows(entries)
    trimmed = [row[: len(headers)] for row in rows]
    cols = "l l l r r r r r r r"
    lines = [
        "% Requires \\usepackage{booktabs}",
        "\\begin{table}[ht]",
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(_latex_escape(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in trimmed:
        lines.append(" & ".join(_latex_escape(c) for c in row) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Final validation loss and KV-cache width per attention variant (matched "
        "parameter target; cache width in elements per token per layer).}",
        "\\label{tab:variants}",
        "\\end{table}",
        "",
    ]
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return text


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_pdf(fig, path: str) -> str:
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return path


def _placeholder(title: str, message: str, path: str) -> str:
    _setup_style()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center")
    ax.set_axis_off()
    return _save_pdf(fig, path)


def _error_envelope(values: list[float]):
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def plot_loss_vs_cache_pdf(entries: list[dict], path: str) -> str:
    _setup_style()
    valid = [
        e for e in entries
        if e["final_val_loss"] is not None and e["cache_elements"] is not None
    ]
    if not valid:
        return _placeholder(
            "Validation loss vs KV-cache size",
            "no completed runs with validation loss",
            path,
        )
    fig, ax = plt.subplots(figsize=(7, 4.6))
    styles = {
        "gqa": dict(color=CB_PALETTE["gqa"], marker="o", linestyle="-", label="GQA"),
        "mla": dict(color=CB_PALETTE["mla"], marker="s", linestyle="-", label="MLA"),
    }
    for variant in ("gqa", "mla"):
        subset = [e for e in valid if e["variant"] == variant]
        if not subset:
            continue
        grouped: dict[int, list[float]] = {}
        for e in subset:
            grouped.setdefault(int(e["cache_elements"]), []).append(float(e["final_val_loss"]))
        xs, means, errs = [], [], []
        for x in sorted(grouped):
            mean, std = _error_envelope(grouped[x])
            xs.append(x)
            means.append(mean)
            errs.append(std or 0.0)
        has_error = any(err > 0 for err in errs)
        if has_error:
            ax.errorbar(
                xs, means, yerr=errs, capsize=3, elinewidth=1.2,
                **styles[variant],
            )
        else:
            ax.plot(xs, means, **styles[variant])
    mha = [e for e in valid if e["variant"] == "mha"]
    if mha:
        grouped = {}
        for e in mha:
            grouped.setdefault(int(e["cache_elements"]), []).append(float(e["final_val_loss"]))
        xs, means, errs = [], [], []
        for x in sorted(grouped):
            mean, std = _error_envelope(grouped[x])
            xs.append(x)
            means.append(mean)
            errs.append(std or 0.0)
        if any(err > 0 for err in errs):
            ax.errorbar(
                xs, means, yerr=errs, capsize=3, elinewidth=1.2,
                color=CB_PALETTE["mha"], marker="*", markersize=11, linestyle="none",
                label="MHA reference",
            )
        else:
            ax.scatter(
                xs, means, color=CB_PALETTE["mha"], marker="*", s=160,
                label="MHA reference", zorder=5,
            )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("KV-cache elements per token per layer")
    ax.set_ylabel("final validation loss (nats)")
    ax.set_title("Validation loss vs KV-cache size")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    return _save_pdf(fig, path)


def _select_main_runs(entries: list[dict]) -> list[dict]:
    selected = []
    for variant in VARIANT_ORDER:
        candidates = [
            e for e in entries
            if e["variant"] == variant
            and e["final_val_loss"] is not None
            and e["model_type"] == "moe"
        ] or [
            e for e in entries
            if e["variant"] == variant and e["final_val_loss"] is not None
        ]
        if not candidates:
            continue
        max_tokens = max(e["tokens_seen"] or 0 for e in candidates)
        best = [e for e in candidates if (e["tokens_seen"] or 0) == max_tokens]
        primary = [e for e in best if "gqa2_mla224" in e["run"] or "primary" in e["run"]]
        if primary:
            best = primary
        selected.extend(best)
    return selected


def plot_loss_vs_tokens_pdf(entries: list[dict], path: str) -> str:
    _setup_style()
    main = _select_main_runs(entries)
    if not main:
        return _placeholder(
            "Validation loss vs tokens",
            "no main runs with validation loss",
            path,
        )
    fig, ax = plt.subplots(figsize=(7, 4.6))
    markers = ["o", "s", "^", "D", "v", "P"]
    for idx, entry in enumerate(main):
        variant = entry["variant"]
        color = CB_PALETTE.get(variant, CB_PALETTE["gray"])
        points = []
        for row in entry["eval_records"]:
            tokens = row.get("tokens_seen")
            val = row.get("val_loss")
            if tokens is None or val is None:
                continue
            points.append((float(tokens), float(val)))
        points.sort()
        if not points:
            points = [
                (float(entry["tokens_seen"]), float(entry["final_val_loss"]))
            ]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        seed = entry["seed"]
        label = variant.upper() + (f" seed {seed}" if seed is not None else "")
        if len(xs) > 1:
            ax.plot(
                xs, ys, color=color, marker=markers[idx % len(markers)],
                markersize=4, linewidth=1.7, label=f"{label} ({entry['run']})",
            )
        else:
            ax.scatter(
                xs, ys, color=color, marker=markers[idx % len(markers)],
                s=60, label=f"{label} ({entry['run']})",
            )
    ax.set_xlabel("training tokens seen")
    ax.set_ylabel("validation loss (nats)")
    ax.set_title("Validation loss vs tokens (main runs)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    return _save_pdf(fig, path)


def plot_infer_pdf(rows: list[dict], path: str) -> str:
    _setup_style()
    usable = [
        r for r in rows
        if not r.get("oom")
        and r.get("decode_tok_s") is not None
        and r.get("context_length") is not None
    ]
    if not usable:
        return _placeholder(
            "Decode speed and peak memory vs context",
            "no inference benchmark rows",
            path,
        )
    fig, (ax_speed, ax_mem) = plt.subplots(1, 2, figsize=(11, 4.4))
    groups: dict[tuple, list[dict]] = {}
    for row in usable:
        variant = row.get("variant", "unknown")
        absorbed = (
            "absorbed" if row.get("absorbed") else ("naive" if variant == "mla" else "")
        )
        batch = row.get("batch_size", 1)
        key = (variant, absorbed, batch)
        groups.setdefault(key, []).append(row)
    markers = ["o", "s", "^", "D", "v", "P"]
    for idx, key in enumerate(sorted(groups, key=lambda k: str(k))):
        variant, absorbed, batch = key
        subset = sorted(groups[key], key=lambda r: r["context_length"])
        xs = [r["context_length"] for r in subset]
        speed = [r["decode_tok_s"] for r in subset]
        mem = [
            (r.get("peak_memory_allocated_bytes") or 0) / (1024 * 1024)
            for r in subset
        ]
        color = CB_PALETTE.get(variant, CB_PALETTE["gray"])
        style = "-" if batch == 1 else "--"
        label = variant.upper()
        if absorbed:
            label += f" {absorbed}"
        label += f" batch {batch}"
        marker = markers[idx % len(markers)]
        ax_speed.plot(xs, speed, color=color, linestyle=style, marker=marker,
                      markersize=4, label=label)
        ax_mem.plot(xs, mem, color=color, linestyle=style, marker=marker,
                    markersize=4, label=label)
    for ax in (ax_speed, ax_mem):
        ax.set_xscale("log", base=2)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("context length (tokens)")
    ax_speed.set_ylabel("decode tokens/s (tokens/s)")
    ax_speed.set_title("Decode throughput")
    ax_mem.set_ylabel("peak allocated memory (MiB)")
    ax_mem.set_title("Peak memory")
    ax_speed.legend(loc="best", fontsize=7)
    fig.suptitle("Inference: decode speed and peak memory vs context")
    return _save_pdf(fig, path)


def plot_expert_load_pdf(entries: list[dict], path: str) -> str:
    _setup_style()
    with_stats = [e for e in entries if e.get("expert_stats")]
    if not with_stats:
        return _placeholder(
            "Expert load",
            "no eval records with expert_stats",
            path,
        )
    primary = [
        e for e in with_stats if "gqa2_mla224" in e["run"] or "primary" in e["run"]
    ]
    chosen = (primary or with_stats)[0]
    stats = chosen["expert_stats"]
    layers = sorted(stats, key=lambda s: s.get("layer", 0))
    fig, (ax_frac, ax_max) = plt.subplots(1, 2, figsize=(11, 4.4))
    n_experts = max((len(layer.get("tokens_per_expert", [])) for layer in layers), default=0)
    if n_experts:
        x_exp = list(range(n_experts))
        layer_curves = []
        for layer in layers:
            frac = layer.get("tokens_per_expert", [])
            if len(frac) == n_experts:
                ax_frac.plot(x_exp, frac, color=CB_PALETTE["gray"], alpha=0.35,
                             linewidth=1.0)
                layer_curves.append(frac)
        if layer_curves:
            mean_frac = [
                sum(curve[i] for curve in layer_curves) / len(layer_curves)
                for i in range(n_experts)
            ]
            ax_frac.plot(x_exp, mean_frac, color=CB_PALETTE["gqa"], marker="o",
                         linewidth=2.0, label=f"mean over {len(layer_curves)} layers")
            ax_frac.axhline(1.0 / n_experts, color=CB_PALETTE["aux1"], linestyle="--",
                            linewidth=1.4, label="uniform")
            ax_frac.set_xticks(x_exp)
            ax_frac.set_xlabel("expert index")
            ax_frac.set_ylabel("assignment fraction (tokens per expert)")
            ax_frac.set_title("Tokens per expert")
            ax_frac.grid(True, alpha=0.25)
            ax_frac.legend(loc="best")
    layer_idx = [layer.get("layer", i) for i, layer in enumerate(layers)]
    max_load = [layer.get("max_load", 0.0) for layer in layers]
    ax_max.plot(layer_idx, max_load, color=CB_PALETTE["mla"], marker="s", linewidth=1.7)
    ax_max.axhline(1.0, color=CB_PALETTE["aux1"], linestyle="--", linewidth=1.4,
                   label="perfect balance")
    ax_max.set_xlabel("layer index")
    ax_max.set_ylabel("busiest expert load / uniform")
    ax_max.set_title("Max load per layer")
    ax_max.grid(True, alpha=0.25)
    ax_max.legend(loc="best")
    fig.suptitle(f"Expert load — {chosen['run']}")
    return _save_pdf(fig, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", "--results-dir", dest="results_dir", default="results")
    parser.add_argument("--matching", default=None)
    parser.add_argument("--infer-json", default="results/infer_bench.json")
    parser.add_argument("--out-md", default=os.path.join("results", "summary.md"))
    parser.add_argument("--out-tex", default=os.path.join("results", "summary.tex"))
    parser.add_argument("--out-dir", default=os.path.join("results", "figures"))
    parser.add_argument("--out-pdf", default=None, help="path for the loss-vs-cache figure")
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="only include runs with this step budget (0 = all)",
    )
    args = parser.parse_args(argv)

    entries = load_summaries(args.results_dir, steps_filter=args.steps)
    if not entries:
        raise SystemExit(f"no run summaries or result files in {args.results_dir}")
    infer_rows = load_infer_rows(args.infer_json)
    os.makedirs(args.out_dir, exist_ok=True)
    figures = {
        "Validation loss vs KV-cache size": args.out_pdf
        or os.path.join(args.out_dir, "loss_vs_cache.pdf"),
        "Validation loss vs tokens": os.path.join(args.out_dir, "loss_vs_tokens.pdf"),
        "Decode speed and peak memory vs context": os.path.join(
            args.out_dir, "infer_speed_memory.pdf"
        ),
        "Expert load": os.path.join(args.out_dir, "expert_load.pdf"),
    }
    plot_loss_vs_cache_pdf(entries, figures["Validation loss vs KV-cache size"])
    plot_loss_vs_tokens_pdf(entries, figures["Validation loss vs tokens"])
    plot_infer_pdf(infer_rows, figures["Decode speed and peak memory vs context"])
    plot_expert_load_pdf(entries, figures["Expert load"])
    write_markdown(args.out_md, entries, figures)
    write_latex(args.out_tex, entries)

    headers, rows = _run_table_rows(entries)
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    for row in [headers, ["-" * w for w in widths], *rows]:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    print(f"wrote {args.out_md}")
    print(f"wrote {args.out_tex}")
    for label, fig_path in figures.items():
        print(f"wrote {fig_path} ({label})")


if __name__ == "__main__":
    main()