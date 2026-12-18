"""Self-contained zero-shot evaluation (ARC-Easy, HellaSwag, PIQA, SciQ).

Scores each choice by its log-likelihood under the checkpoint (sum of token
log-probabilities for the continuation) and reports ``acc`` (argmax total
log-likelihood) and ``acc_norm`` (argmax log-likelihood per continuation token).
Uses HF ``datasets`` for the standard task sets (or ``--examples-json`` for a
local normalized JSON list) and needs only this repo + ``datasets``/``tokenizers``;
no lm-eval dependency.

Example (T4 fp16):
    python scripts/eval_zero_shot.py \
      --run-dir /content/drive/MyDrive/our_llm/runs/moe_gqa_gqa2_mla224_s123 \
      --tokenizer-path /content/drive/MyDrive/our_llm/tokenizer/tokenizer.json \
      --tasks arc_easy,hellaswag,piqa,sciq --device cuda --precision fp16 \
      --batch-size 16 --out /content/drive/MyDrive/our_llm/results/zero_shot.json
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import checkpoint as ckpt_ops
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel

TASK_SPECS = {
    "arc_easy": {
        "dataset": "allenai/ai2_arc",
        "config": "ARC-Easy",
        "split": "test",
    },
    "hellaswag": {
        "dataset": "Rowan/hellaswag",
        "config": None,
        "split": "validation",
    },
    "piqa": {
        "dataset": "piqa",
        "config": None,
        "split": "validation",
    },
    "sciq": {
        "dataset": "allenai/sciq",
        "config": None,
        "split": "test",
    },
}
ALL_TASKS = tuple(TASK_SPECS)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- task record normalization ----------------------------------------------
def normalize_record(task: str, record: dict) -> dict:
    """Convert one raw dataset record (or normalized dict) to context/choices."""
    if all(key in record for key in ("context", "choices", "label")):
        return {
            "context": str(record["context"]),
            "choices": [str(c) for c in record["choices"]],
            "label": int(record["label"]),
        }
    if task == "arc_easy":
        choices = record["choices"]
        texts = choices.get("text", choices) if isinstance(choices, dict) else choices
        labels = (
            choices.get("label", [])
            if isinstance(choices, dict)
            else [str(i) for i in range(len(texts))]
        )
        answer = str(record["answerKey"])
        label = list(labels).index(answer) if answer in labels else int(answer)
        return {
            "context": f"Question: {record['question']}\nAnswer:",
            "choices": [str(t) for t in texts],
            "label": int(label),
        }
    if task == "hellaswag":
        return {
            "context": str(record["ctx"]),
            "choices": [str(e) for e in record["endings"]],
            "label": int(record["label"]),
        }
    if task == "piqa":
        return {
            "context": f"Question: {record['goal']}\nAnswer:",
            "choices": [str(record["sol1"]), str(record["sol2"])],
            "label": int(record["label"]),
        }
    if task == "sciq":
        choices = [str(record["correct_answer"])]
        for key in ("distractor1", "distractor2", "distractor3"):
            if record.get(key) is not None:
                choices.append(str(record[key]))
        return {
            "context": f"Question: {record['question']}\nAnswer:",
            "choices": choices,
            "label": 0,
        }
    raise ValueError(f"unknown task {task!r}")


def load_examples_from_json(path: str, task: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and "records" in data:
        data = data["records"]
    if not isinstance(data, list):
        raise ValueError(f"examples JSON {path} must be a list or {{'records': [...]}}")
    examples = []
    for index, record in enumerate(data):
        if "task" in record and record["task"] not in (None, task):
            continue
        if "record" in record and isinstance(record["record"], dict):
            record = record["record"]
        examples.append(normalize_record(task, record))
    return examples


def load_task_examples(task: str, *, limit: int | None = None) -> list[dict]:
    """Load and normalize a standard zero-shot task via HF ``datasets``."""
    spec = TASK_SPECS[task]
    from datasets import load_dataset

    dataset = load_dataset(
        spec["dataset"],
        name=spec["config"],
        split=spec["split"],
        streaming=True,
    )
    examples = []
    for record in dataset:
        examples.append(normalize_record(task, dict(record)))
        if limit is not None and len(examples) >= limit:
            break
    return examples


# --- log-likelihood scoring --------------------------------------------------
@torch.no_grad()
def score_requests(
    model: GPTModel,
    tokenizer,
    requests: list[dict],
    *,
    batch_size: int = 8,
    max_length: int | None = None,
    device: torch.device | str = "cpu",
    precision: str = "fp32",
    pad_id: int = 0,
) -> list[list[dict]]:
    """Score every choice of each request: list of {sum_logprob, tokens, logprob}.

    ``sum_logprob`` is the total log P(choice tokens | context); ``logprob`` is
    it divided by the number of choice tokens (used by acc_norm).
    """
    device = torch.device(device)
    if precision not in {"fp32", "fp16"}:
        raise ValueError(f"unknown precision {precision!r}")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("fp16 scoring requires a CUDA device; pass --precision fp32 on CPU")
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    limit = int(max_length) if max_length else int(model.cfg.context_length)

    items: list[dict] = []
    for req_index, request in enumerate(requests):
        context_ids = encode(request["context"])
        for choice_index, choice in enumerate(request["choices"]):
            text = choice if choice.startswith((" ", "\n")) else " " + choice
            choice_ids = encode(text)
            if not choice_ids:
                # Empty tokenization: score as impossible.
                items.append(
                    {
                        "req": req_index,
                        "choice": choice_index,
                        "ctx": [0],
                        "choice_ids": [],
                        "empty": True,
                    }
                )
                continue
            if len(choice_ids) >= limit:
                # Keep one context token and truncate the continuation.
                choice_ids = choice_ids[: max(1, limit - 1)]
            if not context_ids:
                context_ids = [pad_id]
            allowed_ctx = max(1, limit - len(choice_ids))
            ctx = context_ids[-allowed_ctx:]
            items.append(
                {
                    "req": req_index,
                    "choice": choice_index,
                    "ctx": ctx,
                    "choice_ids": choice_ids,
                    "empty": False,
                }
            )

    results: list[list[dict]] = [
        [
            {"sum_logprob": -1e9, "tokens": 0, "logprob": -1e9}
            for _ in request["choices"]
        ]
        for request in requests
    ]
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if precision == "fp16"
        else contextlib.nullcontext()
    )
    batch_size = max(1, int(batch_size))
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        real = [item for item in batch if not item["empty"]]
        for item in batch:
            if item["empty"]:
                continue
        if not real:
            continue
        seqs = [item["ctx"] + item["choice_ids"] for item in real]
        max_len = max(len(seq) for seq in seqs)
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        for row, seq in enumerate(seqs):
            ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        ids = ids.to(device)
        with autocast:
            logits = model(ids)
            log_probs = F.log_softmax(logits.float(), dim=-1)
        log_probs = log_probs[:, :-1, :]  # predicts token t+1 at position t
        for row, item in enumerate(real):
            ctx_len = len(item["ctx"])
            choice_ids = item["choice_ids"]
            n = len(choice_ids)
            positions = torch.arange(ctx_len - 1, ctx_len - 1 + n, device=device)
            targets = torch.tensor(choice_ids, dtype=torch.long, device=device)
            token_lp = log_probs[row, positions, targets]
            total = float(token_lp.sum().item())
            results[item["req"]][item["choice"]] = {
                "sum_logprob": total,
                "tokens": int(n),
                "logprob": total / max(n, 1),
            }
    return results


def score_dataset(
    model: GPTModel,
    tokenizer,
    examples: list[dict],
    *,
    batch_size: int = 8,
    max_length: int | None = None,
    device: torch.device | str = "cpu",
    precision: str = "fp32",
) -> list[list[dict]]:
    return score_requests(
        model,
        tokenizer,
        examples,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        precision=precision,
    )


def summarize_scores(examples: list[dict], scores: list[list[dict]]) -> dict:
    """Compute acc / acc_norm over examples from per-choice scores."""
    if len(examples) != len(scores):
        raise ValueError("examples and scores length mismatch")
    correct = 0
    correct_norm = 0
    for example, choice_scores in zip(examples, scores):
        if not choice_scores:
            continue
        pred = max(range(len(choice_scores)), key=lambda i: choice_scores[i]["sum_logprob"])
        pred_norm = max(range(len(choice_scores)), key=lambda i: choice_scores[i]["logprob"])
        label = int(example["label"])
        if pred == label:
            correct += 1
        if pred_norm == label:
            correct_norm += 1
    n = len(examples)
    return {
        "n": n,
        "acc": (correct / n) if n else 0.0,
        "acc_norm": (correct_norm / n) if n else 0.0,
    }


# --- model / checkpoint ------------------------------------------------------
def load_checkpoint(path: str, *, device: str = "cpu") -> tuple[GPTModel, GPTConfig]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint {path} did not contain a state dict")
    cfg_dict = state.get("config")
    if cfg_dict is None:
        # Legacy checkpoint: config might only exist in sibling summary.json.
        summary_path = os.path.join(os.path.dirname(os.path.abspath(path)), "..", "summary.json")
        if os.path.isfile(summary_path):
            with open(summary_path, "r", encoding="utf-8") as handle:
                cfg_dict = json.load(handle).get("config")
    if cfg_dict is None:
        raise ValueError(f"checkpoint {path} has no config; cannot build GPTModel")
    cfg = GPTConfig(**cfg_dict)
    model = GPTModel(cfg)
    model_state = state.get("model", state)
    model.load_state_dict(model_state)
    model.eval()
    model.to(torch.device(device))
    return model, cfg


def resolve_run_checkpoint(run_dir: str) -> str:
    run_dir = os.path.abspath(run_dir)
    best = os.path.join(run_dir, "checkpoints", "best.pt")
    if os.path.isfile(best):
        return best
    latest = ckpt_ops.find_latest(run_dir)
    if latest:
        return latest
    candidates = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "step_*.pt")))
    if candidates:
        return candidates[-1]
    raise FileNotFoundError(f"no checkpoint found under {run_dir}")


def load_tokenizer(path: str):
    from tokenizers import Tokenizer

    if not os.path.isfile(path):
        raise FileNotFoundError(f"tokenizer not found: {path}")
    return Tokenizer.from_file(path)


def evaluate_task(
    model: GPTModel,
    tokenizer,
    examples: list[dict],
    *,
    batch_size: int = 8,
    max_length: int | None = None,
    device: str = "cpu",
    precision: str = "fp32",
) -> dict:
    scores = score_dataset(
        model,
        tokenizer,
        examples,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        precision=precision,
    )
    return summarize_scores(examples, scores)


def evaluate(
    *,
    checkpoint: str,
    tokenizer_path: str,
    tasks: list[str],
    examples_by_task: dict[str, list[dict]] | None = None,
    limit: int | None = None,
    batch_size: int = 16,
    max_length: int | None = None,
    device: str = "cpu",
    precision: str = "fp32",
) -> dict:
    if not checkpoint:
        raise ValueError("checkpoint path is required")
    device_obj = torch.device(device)
    model, cfg = load_checkpoint(checkpoint, device=str(device_obj))
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = len(tokenizer.get_vocab())
    if vocab_size != cfg.vocab_size:
        raise ValueError(
            f"tokenizer vocab_size {vocab_size} != checkpoint vocab_size {cfg.vocab_size}"
        )
    if max_length is None:
        max_length = int(cfg.context_length)
    results = {}
    for task in tasks:
        if task not in TASK_SPECS:
            raise ValueError(f"unknown task {task!r}; known: {', '.join(ALL_TASKS)}")
        started = time.perf_counter()
        if examples_by_task is not None and task in examples_by_task:
            examples = examples_by_task[task]
        else:
            examples = load_task_examples(task, limit=limit)
        metrics = evaluate_task(
            model,
            tokenizer,
            examples,
            batch_size=batch_size,
            max_length=max_length,
            device=str(device_obj),
            precision=precision,
        )
        metrics.update(
            {
                "dataset": TASK_SPECS[task]["dataset"],
                "config": TASK_SPECS[task]["config"],
                "split": TASK_SPECS[task]["split"],
                "elapsed_s": round(time.perf_counter() - started, 3),
            }
        )
        results[task] = metrics
    return {
        "checkpoint": os.path.abspath(checkpoint),
        "tokenizer_path": os.path.abspath(tokenizer_path),
        "tokenizer_hash": _sha256_file(tokenizer_path),
        "config": cfg.to_dict(),
        "device": str(device_obj),
        "precision": precision,
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "tasks": results,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "created_at": _now(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="checkpoint .pt path")
    parser.add_argument(
        "--run-dir", default=None, help="run dir: uses best.pt if present else latest checkpoint"
    )
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument(
        "--tasks", default="arc_easy,hellaswag,piqa,sciq",
        help="comma-separated subset of arc_easy,hellaswag,piqa,sciq",
    )
    parser.add_argument("--limit", type=int, default=None, help="max examples per task")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument(
        "--examples-json",
        default=None,
        help="offline normalized examples JSON (list of context/choices/label)",
    )
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    checkpoint = args.checkpoint
    if checkpoint is None:
        if not args.run_dir:
            raise SystemExit("pass --checkpoint or --run-dir")
        checkpoint = resolve_run_checkpoint(args.run_dir)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    for task in tasks:
        if task not in TASK_SPECS:
            raise SystemExit(f"unknown task {task!r}; known: {', '.join(ALL_TASKS)}")
    examples_by_task = None
    if args.examples_json:
        examples_by_task = {}
        raw_records = json.loads(Path(args.examples_json).read_text(encoding="utf-8"))
        if isinstance(raw_records, dict) and "records" in raw_records:
            raw_records = raw_records["records"]
        if not isinstance(raw_records, list):
            raise SystemExit("--examples-json must contain a list of records")
        if len(tasks) == 1:
            examples_by_task[tasks[0]] = load_examples_from_json(args.examples_json, tasks[0])
        else:
            for task in tasks:
                examples_by_task[task] = [
                    normalize_record(task, record["record"] if "record" in record and isinstance(record["record"], dict) else record)
                    for record in raw_records
                    if record.get("task") in (None, task)
                ]
    payload = evaluate(
        checkpoint=checkpoint,
        tokenizer_path=args.tokenizer_path,
        tasks=tasks,
        examples_by_task=examples_by_task,
        limit=args.limit,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        precision=args.precision,
    )
    out = args.out
    if out is None:
        if args.run_dir:
            name = os.path.basename(os.path.abspath(args.run_dir).rstrip(os.sep))
            out = os.path.join("results", f"zero_shot_{name}.json")
        else:
            out = os.path.join("results", "zero_shot.json")
    payload["output"] = out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = f"{out}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, out)
    for task, metrics in payload["tasks"].items():
        print(
            f"[zero_shot] {task}: n={metrics['n']} acc={metrics['acc']:.4f} "
            f"acc_norm={metrics['acc_norm']:.4f}"
        )
    print(f"[zero_shot] wrote {out}")
    return payload


if __name__ == "__main__":
    main()