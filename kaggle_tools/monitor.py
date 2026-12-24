"""Monitor helpers for Kaggle logs: print the last N plain ``[train]`` lines."""

from __future__ import annotations

import os


def last_train_lines(log_path: str, n: int = 5) -> list[str]:
    """Return the last ``n`` lines beginning with ``[train]`` (no tqdm CRs)."""
    if not log_path or not os.path.isfile(log_path):
        return []
    lines: list[str] = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if line.lstrip().startswith("[train]"):
                lines.append(line)
    if n is None or n <= 0:
        return []
    return lines[-int(n):]


def print_last_train_lines(log_path: str, n: int = 5) -> list[str]:
    """Print the last ``n`` plain ``[train]`` lines; returns them."""
    lines = last_train_lines(log_path, n)
    if not lines:
        print(f"(no [train] lines yet in {log_path})")
        return lines
    for line in lines:
        print(line)
    return lines