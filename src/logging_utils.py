"""Append-only JSONL logging, metric accumulators and atomic summary JSON."""

from __future__ import annotations

import json
import os

from src.data_format import atomic_write_json


class JSONLLogger:
    """Write one JSON object per line, flushing and fsyncing every record."""

    def __init__(self, path: str, append: bool = True):
        self.path = path
        self._mode = "a" if append else "w"
        parent = os.path.dirname(path) or "."
        os.makedirs(parent, exist_ok=True)

    def log(self, record: dict) -> dict:
        if not isinstance(record, dict):
            raise ValueError("JSONL records must be dicts")
        # allow_nan=False is the non-finite guard (raises ValueError on nan/inf).
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        parent = os.path.dirname(self.path) or "."
        os.makedirs(parent, exist_ok=True)
        with open(self.path, self._mode, encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._mode = "a"
        return record


def read_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSONL at {path}:{line_number}: {exc}"
                ) from exc
    return records


class MetricsState:
    """Accumulate train/eval wall time and training tokens."""

    def __init__(
        self,
        train_time_s: float = 0.0,
        eval_time_s: float = 0.0,
        tokens_train: int = 0,
        steps: int = 0,
    ):
        self.train_time_s = float(train_time_s)
        self.eval_time_s = float(eval_time_s)
        self.tokens_train = int(tokens_train)
        self.steps = int(steps)

    def add_train(self, seconds: float, tokens: int, steps: int = 1) -> None:
        self.train_time_s += float(seconds)
        self.tokens_train += int(tokens)
        self.steps += int(steps)

    def add_eval(self, seconds: float) -> None:
        self.eval_time_s += float(seconds)

    @property
    def tokens_per_s(self) -> float:
        return self.tokens_train / max(self.train_time_s, 1e-9)

    def to_dict(self) -> dict:
        return {
            "train_time_s": self.train_time_s,
            "eval_time_s": self.eval_time_s,
            "tokens_train": self.tokens_train,
            "steps": self.steps,
            "tokens_per_s": self.tokens_per_s,
        }


def write_summary_atomic(path: str, summary: dict) -> str:
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    atomic_write_json(path, summary)
    return path