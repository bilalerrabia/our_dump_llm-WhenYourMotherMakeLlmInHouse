"""Summarize results/*.json into a plain-text table and results/summary.md."""

import argparse
import glob
import json
import os


def load_rows(results_dir: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            metrics = json.load(f)
        cfg = metrics["config"]
        rows.append(
            {
                "run": os.path.basename(path)[:-5],
                "pos": cfg["pos_encoding"],
                "attn": cfg["attn_impl"],
                # MLA has no KV heads; its cache footprint shows up in the KV KB column.
                "kv": "--" if cfg["attn_impl"] == "mla" else cfg["n_kv_heads"],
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=os.path.join("results", "summary.md"))
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="only include runs with this step budget (0 = all)",
    )
    args = parser.parse_args()

    rows = load_rows(args.results)
    if args.steps:
        rows = [row for row in rows if row["steps"] == args.steps]
    rows = sorted(rows, key=lambda row: row["val"])
    if not rows:
        raise SystemExit(
            f"no result files in {args.results} with steps={args.steps}"
        )

    table = format_table(rows)
    print(table)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# Run comparison\n\n")
        f.write("Sorted by validation loss (lower is better).\n\n")
        f.write("```\n" + table + "\n```\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()