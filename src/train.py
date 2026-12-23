"""Tiny training/eval harness for GPTModel with data-loader, AMP, resume and logging.

Examples:
    uv run python src/train.py --attn gqa --n-kv-heads 3 --precision fp32 --steps 200
    python -m src.train --data-manifest /content/data/manifest.json \\
        --attn gqa --n-kv-heads 2 --n-experts 4 --top-k 2 \\
        --expert-inner-dim 712 --context-length 512 --micro-batch 8 \\
        --grad-accum 32 --total-tokens 1300000000 --precision fp16 --device cuda
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import checkpoint as ckpt_ops
from src import drive_sync
from src import storage
from src.data_format import atomic_write_json
from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import (
    GPTModel,
    active_param_count,
    kv_cache_bytes,
    param_count,
)
from src.LLM_arch.moe import stats_to_json as moe_stats_to_json
from src.corpus import load_corpus
from src.logging_utils import JSONLLogger, MetricsState, write_summary_atomic
from src.sharded_data import ChunkedBatchLoader, ShardedBatchLoader, ShardManifest
from src.tokenizer import Tokenizer

_UTC = timezone.utc


class PauseController:
    """Wall-clock deadline + SIGTERM/SIGINT pause requests for a training run.

    ``should_pause()`` returns True once the deadline has elapsed or a signal
    handler asked the trainer to stop; the training loop checks it only between
    steps, so the current step always finishes before the full checkpoint,
    ``PAUSED`` marker and exit code 0 are produced.
    """

    def __init__(self, max_wallclock_min: float | None = None, *, clock=time.perf_counter):
        self.max_wallclock_min = (
            float(max_wallclock_min)
            if max_wallclock_min is not None and float(max_wallclock_min) > 0
            else None
        )
        self.clock = clock
        self.deadline = (
            float(clock()) + self.max_wallclock_min * 60.0
            if self.max_wallclock_min is not None
            else None
        )
        self.requested = False
        self.signal_number: int | None = None
        self._previous_handlers: dict = {}
        self._installed = False

    def request(self, signal_number: int | None = None) -> None:
        self.requested = True
        if signal_number is not None and self.signal_number is None:
            self.signal_number = int(signal_number)

    def _handler(self, signum, frame) -> None:  # noqa: ARG002 - signal API
        self.request(signum)

    def install(self, signals=None) -> "PauseController":
        """Install handlers for SIGTERM and SIGINT (main thread only)."""
        if signals is None:
            signals = (signal.SIGTERM, signal.SIGINT)
        for signum in signals:
            try:
                previous = signal.getsignal(signum)
                signal.signal(signum, self._handler)
            except (ValueError, OSError, AttributeError):
                continue
            self._previous_handlers[signum] = previous
        self._installed = True
        return self

    def restore(self) -> None:
        if not self._installed:
            return
        for signum, previous in self._previous_handlers.items():
            try:
                signal.signal(signum, previous)
            except (ValueError, OSError, AttributeError):
                pass
        self._previous_handlers = {}
        self._installed = False

    def wallclock_expired(self) -> bool:
        return self.deadline is not None and float(self.clock()) >= self.deadline

    def should_pause(self) -> bool:
        return bool(self.requested or self.wallclock_expired())

    def signal_name(self) -> str | None:
        if self.signal_number is None:
            return None
        try:
            return signal.Signals(self.signal_number).name
        except ValueError:
            return str(self.signal_number)

    def reason(self) -> str:
        if self.requested:
            name = self.signal_name()
            return f"signal({name or 'unknown'})"
        if self.wallclock_expired():
            return f"max_wallclock_min={self.max_wallclock_min:g}"
        return "signal"


def _malloc_trim() -> None:
    """Return free heap pages to the OS (glibc only; cheap no-op elsewhere)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _now() -> str:
    return datetime.now(_UTC).isoformat(timespec="seconds")


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "--:--:--"
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def _versions() -> dict:
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": None,
        "numpy": np.__version__,
        "driver": None,
    }
    if torch.cuda.is_available():
        try:
            versions["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    try:
        import tokenizers

        versions["tokenizers"] = tokenizers.__version__
    except Exception:
        versions["tokenizers"] = None
    return versions


def _rng_state(device: torch.device) -> dict:
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _scalar_to_python(value):
    if torch.is_tensor(value):
        return value.detach().cpu().item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _cpu_byte_tensor(value) -> torch.Tensor:
    """Return a CPU uint8 tensor suitable for torch RNG state setters.

    ``load_checkpoint(..., map_location=device)`` maps saved CPU RNG byte
    tensors onto the training device, and a checkpoint may also carry an
    unexpected dtype. ``torch.set_rng_state`` and
    ``torch.Generator.set_state`` require a CPU ByteTensor, so normalize both
    device and dtype here.
    """
    if torch.is_tensor(value):
        tensor = value.detach()
    else:
        tensor = torch.as_tensor(value)
    return tensor.to(device="cpu", dtype=torch.uint8).contiguous()


def _normalize_numpy_rng_state(state):
    """Accept tuple/list state and tensor/array keys from any device/dtype."""
    if not isinstance(state, (tuple, list)) or len(state) != 5:
        return state
    name, keys, pos, has_gauss, cached_gaussian = state
    if torch.is_tensor(keys):
        keys = keys.detach().cpu().numpy()
    keys = np.asarray(keys).astype(np.uint32, copy=True)
    return (
        str(_scalar_to_python(name)),
        keys,
        int(_scalar_to_python(pos)),
        int(_scalar_to_python(has_gauss)),
        float(_scalar_to_python(cached_gaussian)),
    )


def _normalize_python_rng_state(state):
    """Restore nested tuples and convert tensor/numpy scalars defensively."""
    if torch.is_tensor(state):
        tensor = state.detach().cpu()
        if tensor.ndim == 0:
            return tensor.item()
        return _normalize_python_rng_state(tensor.tolist())
    if isinstance(state, np.generic):
        return state.item()
    if isinstance(state, (tuple, list)):
        return tuple(_normalize_python_rng_state(item) for item in state)
    return state


def _restore_rng(state: dict, device: torch.device) -> None:
    if not state:
        return
    if state.get("torch") is not None:
        torch.set_rng_state(_cpu_byte_tensor(state["torch"]))
    if state.get("numpy") is not None:
        np.random.set_state(_normalize_numpy_rng_state(state["numpy"]))
    if state.get("python") is not None:
        random.setstate(_normalize_python_rng_state(state["python"]))
    cuda_states = state.get("cuda")
    if torch.cuda.is_available() and cuda_states is not None:
        if torch.is_tensor(cuda_states) or not isinstance(
            cuda_states, (list, tuple)
        ):
            cuda_states = [cuda_states]
        device_count = torch.cuda.device_count()
        for index, cuda_state in enumerate(cuda_states):
            if index >= device_count:
                break
            if cuda_state is None:
                continue
            torch.cuda.set_rng_state(
                _cpu_byte_tensor(cuda_state), torch.device("cuda", index)
            )


def _autocast_ctx(device: torch.device, precision: str):
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _peak_memory(device: torch.device) -> tuple[int, int]:
    if device.type == "cuda":
        return (
            int(torch.cuda.max_memory_allocated()),
            int(torch.cuda.max_memory_reserved()),
        )
    return 0, 0


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _attn_backends(model: GPTModel) -> list[str]:
    backends = getattr(model, "last_attn_backends", None) or []
    return sorted(set(backends))


def _expert_stats_json(model: GPTModel) -> list[dict] | None:
    stats = getattr(model, "last_moe_stats", None)
    if not stats:
        return None
    return [moe_stats_to_json(layer_stats) for layer_stats in stats]


def load_text(path: str, max_chars: int | None = None) -> str:
    """Read a document or every supported document in a directory.

    PDF, DOCX, EPUB, Markdown and plain text are handled by ``src.corpus``;
    directories are walked sorted and joined with a blank line.
    """
    return load_corpus(path, max_chars)


def corpus_tag(text: str, num_merges: int) -> str:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:10]
    return f"{digest}_m{num_merges}"


def get_token_ids(
    text: str,
    num_merges: int,
    vocab_cache: str,
    ids_cache: str,
    force_retrain: bool = False,
) -> list[int]:
    """Train/load the tokenizer and return token ids, caching both."""
    if not force_retrain and os.path.exists(ids_cache):
        print(f"[data] loading token ids from {ids_cache}")
        return np.load(ids_cache).tolist()

    tokenizer = Tokenizer()
    if not force_retrain and os.path.exists(vocab_cache):
        print(f"[data] loading tokenizer from {vocab_cache}")
        tokenizer.load_vocab(vocab_cache)
        print("[data] encoding corpus (one-time, can take a minute)...")
        ids = tokenizer.encode(text)
    else:
        print(f"[data] training tokenizer ({num_merges} merges, one-time)...")
        ids = tokenizer.train(text, num_merges=num_merges)
        os.makedirs(os.path.dirname(vocab_cache) or ".", exist_ok=True)
        tokenizer.save_vocab(vocab_cache)

    os.makedirs(os.path.dirname(ids_cache) or ".", exist_ok=True)
    np.save(ids_cache, np.asarray(ids, dtype=np.int32))
    print(f"[data] cached {len(ids)} token ids -> {ids_cache}")
    return ids


def split_ids(
    ids: list[int], context_length: int, val_fraction: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.tensor(ids, dtype=torch.long)
    n_val = max(context_length + 1, int(len(data) * val_fraction))
    if len(data) - n_val <= context_length + 1:
        raise SystemExit("corpus is too small for the requested context_length")
    return data[:-n_val], data[-n_val:]


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    context_length: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - context_length - 1
    starts = torch.randint(
        0, max_start + 1, (batch_size,), generator=generator
    ).tolist()
    inputs = torch.stack([data[s : s + context_length] for s in starts])
    targets = torch.stack([data[s + 1 : s + context_length + 1] for s in starts])
    return inputs, targets


@torch.no_grad()
def evaluate(
    model: GPTModel,
    data: torch.Tensor,
    batch_size: int,
    context_length: int,
    batches: int,
    device: torch.device,
    seed: int,
) -> float:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(batches):
        inputs, targets = get_batch(data, batch_size, context_length, generator)
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        total += F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), targets.view(-1)
        ).item()
    model.train()
    return total / max(batches, 1)


def build_config(args: argparse.Namespace, vocab_size: int) -> GPTConfig:
    if args.attn == "mha":
        if args.n_kv_heads is not None:
            raise ValueError(
                "--n-kv-heads cannot be set with --attn mha "
                "(use --attn gqa for grouped KV heads)"
            )
        n_kv_heads = None  # GPTConfig resolves MHA to n_heads
    elif args.attn == "gqa":
        if args.n_kv_heads is None:
            raise ValueError(
                "--attn gqa requires an explicit --n-kv-heads "
                "(e.g. --n-kv-heads 2); use --attn mha for full KV heads"
            )
        n_kv_heads = args.n_kv_heads
        if n_kv_heads == args.n_heads:
            raise ValueError(
                "--attn gqa requires --n-kv-heads < --n-heads; "
                "use --attn mha for full KV heads"
            )
    else:  # mla
        if args.n_kv_heads is not None:
            raise ValueError("--n-kv-heads is not valid with --attn mla")
        n_kv_heads = None

    return GPTConfig(
        vocab_size=vocab_size,
        context_length=args.context_length,
        emb_dim=args.emb_dim,
        n_heads=args.n_heads,
        n_kv_heads=n_kv_heads,
        n_layers=args.n_layers,
        drop_rate=args.drop_rate,
        norm_type=args.norm,
        qkv_bias=args.qkv_bias,
        pos_encoding=args.pos,
        rope_base=args.rope_base,
        attn_impl=args.attn,
        attn_kernel=getattr(args, "attn_kernel", "sdpa"),
        kv_lora_rank=args.kv_lora_rank,
        qk_rope_head_dim=args.qk_rope_head_dim,
        mla_kv_norm=args.mla_kv_norm,
        n_experts=args.n_experts,
        top_k=args.top_k,
        aux_loss_coef=args.aux_loss_coef,
        expert_inner_dim=args.expert_inner_dim,
        moe_dispatch=getattr(args, "moe_dispatch", "sorted"),
        expert_stats=getattr(args, "expert_stats", True),
    )


def build_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Split params into decayed Linear weights and everything else.

    Weight decay applies only to ``nn.Linear`` weight matrices. Biases,
    embeddings, and normalization parameters (RMSNorm/LayerNorm) are in the
    zero-decay group.
    """
    decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            decay_ids.add(id(module.weight))
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in decay_ids:
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def make_lr_lambda(steps: int, warmup_steps: int | None, lr_min_frac: float):
    """Linear warmup then cosine decay to ``lr_min_frac`` of peak LR."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    warmup = (
        max(1, int(round(0.025 * steps)))
        if warmup_steps is None
        else max(1, int(warmup_steps))
    )

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if steps <= warmup:
            return 1.0
        progress = (step - warmup) / float(max(1, steps - 1 - warmup))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(lr_min_frac) + (1.0 - float(lr_min_frac)) * cosine

    lr_lambda.warmup_steps = warmup
    return lr_lambda


def derive_grad_accum(
    micro_batch: int,
    grad_accum: int,
    global_batch_tokens: int,
    context_length: int,
) -> int:
    if micro_batch < 1 or grad_accum < 1:
        raise ValueError("micro_batch and grad_accum must be >= 1")
    if global_batch_tokens and global_batch_tokens > 0:
        tokens_per_micro = micro_batch * context_length
        if global_batch_tokens % tokens_per_micro != 0:
            raise ValueError(
                f"global_batch_tokens {global_batch_tokens} must be divisible by "
                f"micro_batch*context_length = {tokens_per_micro}"
            )
        return global_batch_tokens // tokens_per_micro
    return grad_accum


def halve_batch_shape(micro_batch: int, grad_accum: int) -> tuple[int, int]:
    """Halve the micro-batch while keeping micro_batch*grad_accum constant."""
    if micro_batch <= 1:
        raise ValueError("cannot halve micro_batch=1")
    product = micro_batch * grad_accum
    for candidate in range(micro_batch // 2, 0, -1):
        if product % candidate == 0:
            return candidate, product // candidate
    return 1, product


def optimizer_step_amp(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    scheduler,
    grad_clip: float,
    precision: str,
) -> tuple[float, bool]:
    """Clip gradients after unscale and step optimizer; skip LR on overflow."""
    if precision == "fp16":
        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        grad_norm = float(grad_norm_t.detach().float().item())
        scale_before = scaler.get_scale() if scaler is not None else 1.0
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
            scale_after = scaler.get_scale()
            skipped = scale_after < scale_before
        else:
            optimizer.step()
            skipped = False
        if not skipped:
            scheduler.step()
        return grad_norm, skipped
    grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    grad_norm = float(grad_norm_t.detach().float().item())
    optimizer.step()
    scheduler.step()
    return grad_norm, False


def _eval_with_amp(
    model: GPTModel,
    cfg: GPTConfig,
    device: torch.device,
    *,
    precision: str,
    eval_batches: int,
    micro_batch: int,
    val_data: torch.Tensor | None = None,
    data_loader: ShardedBatchLoader | None = None,
    seed: int = 123,
) -> float:
    model.eval()
    total = 0.0
    batches = max(1, int(eval_batches))
    generator = torch.Generator().manual_seed(seed) if val_data is not None else None
    if data_loader is not None:
        data_loader.reset_val()
    autocast = _autocast_ctx(device, precision)
    with torch.no_grad():
        for _ in range(batches):
            if data_loader is not None:
                inputs, targets = data_loader.next_val_batch()
            else:
                inputs, targets = get_batch(
                    val_data, micro_batch, cfg.context_length, generator
                )
            inputs, targets = inputs.to(device), targets.to(device)
            with autocast:
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits.float().view(-1, cfg.vocab_size), targets.view(-1)
                )
            total += float(loss.detach().float().item())
    model.train()
    return total / batches


def train_model(
    cfg: GPTConfig,
    train_data: torch.Tensor | None = None,
    val_data: torch.Tensor | None = None,
    *,
    steps: int | None = None,
    batch_size: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    eval_every: int = 50,
    eval_batches: int = 10,
    seed: int = 123,
    device: torch.device | str = "cpu",
    log_every: int = 25,
    show_progress: bool = True,
    checkpoint_path: str | None = None,
    beta2: float = 0.95,
    beta1: float = 0.9,
    lr_min_frac: float = 0.1,
    warmup_steps: int | None = None,
    micro_batch: int | None = None,
    grad_accum: int = 1,
    precision: str = "fp32",
    data_loader: ShardedBatchLoader | None = None,
    data_seed: int | None = None,
    eval_every_tokens: int = 0,
    compile_model: bool = False,
    save_every_min: float = 0.0,
    keep_last: int = 3,
    keep_best: int = 1,
    run_dir: str | None = None,
    ckpt_dir: str | None = None,
    resume: str = "none",
    metrics_jsonl: str | None = None,
    summary_json: str | None = None,
    manifest_hash: str | None = None,
    tokenizer_hash: str | None = None,
    dataset_desc: str | None = None,
    tokenizer_desc: str | None = None,
    save_at_end: bool = True,
    stop_step: int | None = None,
    total_tokens: int | None = None,
    sync_dir: str | None = None,
    sync_keep_last: int = drive_sync.DEFAULT_SYNC_KEEP_LAST,
    sync_max_bytes: int = drive_sync.DEFAULT_SYNC_MAX_BYTES,
    max_wallclock_min: float | None = None,
    pause_controller: PauseController | None = None,
) -> tuple[dict, GPTModel]:
    if device is None:
        device = torch.device("cpu")
    device = torch.device(device)
    if precision not in {"fp32", "fp16"}:
        raise ValueError(f"unknown precision {precision!r}")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError(
            "fp16 autocast requires a CUDA device; pass --precision fp32 on CPU"
        )
    if pause_controller is None:
        pause_controller = PauseController(max_wallclock_min)
    elif (
        max_wallclock_min is not None
        and float(max_wallclock_min) > 0
        and pause_controller.max_wallclock_min is None
    ):
        pause_controller.max_wallclock_min = float(max_wallclock_min)
        pause_controller.deadline = (
            time.perf_counter() + float(max_wallclock_min) * 60.0
        )
    if micro_batch is None:
        micro_batch = int(batch_size)
    micro_batch = int(micro_batch)
    grad_accum = int(grad_accum)
    if data_loader is not None:
        if data_loader.context_length != cfg.context_length:
            raise ValueError(
                "data_loader context_length does not match cfg.context_length"
            )
        if (data_loader.micro_batch, data_loader.grad_accum) != (
            micro_batch,
            grad_accum,
        ):
            # Accept a loader configured with the same global windows/step.
            if (
                data_loader.micro_batch * data_loader.grad_accum
                != micro_batch * grad_accum
            ):
                raise ValueError(
                    "data_loader micro_batch*grad_accum differs from training setup"
                )
            data_loader.set_micro_batch(micro_batch, grad_accum)
    if steps is None:
        if total_tokens is not None and total_tokens > 0:
            per_step = micro_batch * grad_accum * cfg.context_length
            steps = int(math.ceil(total_tokens / per_step))
        else:
            steps = 200
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if eval_every_tokens and data_loader is None:
        raise ValueError("eval_every_tokens requires a sharded data loader")

    if run_dir is not None:
        os.makedirs(run_dir, exist_ok=True)
        if ckpt_dir is None:
            ckpt_dir = os.path.join(run_dir, ckpt_ops.CHECKPOINT_DIRNAME)
        if metrics_jsonl is None:
            metrics_jsonl = os.path.join(run_dir, "metrics.jsonl")
        if summary_json is None:
            summary_json = os.path.join(run_dir, "summary.json")
    if ckpt_dir is not None:
        os.makedirs(ckpt_dir, exist_ok=True)

    torch.manual_seed(seed)
    model = GPTModel(cfg).to(device)
    if compile_model:
        model = torch.compile(model)

    total_params = param_count(model)
    active_params = active_param_count(model)
    print(
        f"[model] total params {total_params:,} | active {active_params:,} "
        f"| attn={cfg.attn_impl} pos={cfg.pos_encoding} "
        f"experts={cfg.n_experts} top_k={cfg.top_k} precision={precision}"
    )

    optimizer = torch.optim.AdamW(
        build_param_groups(model, weight_decay),
        lr=lr,
        betas=(beta1, beta2),
    )
    lr_lambda = make_lr_lambda(steps, warmup_steps, lr_min_frac)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if precision == "fp16" else None
    generator = torch.Generator().manual_seed(seed + 1)

    train_curve: list[dict] = []
    val_curve: list[dict] = []
    step_losses: list[float] = []
    metrics_state = MetricsState()
    tokens_seen = 0
    best_val_loss: float | None = None
    overflow_count = 0
    nonfinite_grad_count = 0
    oom_events: list[dict] = []
    last_eval_step = 0
    last_eval_tokens = 0
    final_val: float | None = None
    last_peak_alloc = 0
    last_peak_reserved = 0
    start_step = 0
    last_save_wall = time.time()
    checkpoint_path_latest: str | None = None
    interval_steps = 0
    interval_tokens = 0
    interval_train_time = 0.0
    interval_ce_sum = 0.0
    interval_aux_sum = 0.0
    interval_aux_count = 0
    interval_grad_sum = 0.0
    interval_nonfinite_grads = 0
    interval_checkpoint_time = 0.0
    paused = False
    pause_reason: str | None = None
    paused_step = 0

    logger = JSONLLogger(metrics_jsonl, append=True) if metrics_jsonl else None
    summary_path = summary_json
    total_steps_scheduled = steps
    steps = steps if stop_step is None else min(steps, int(stop_step))
    start_wall = time.perf_counter()

    if resume not in {"none", None}:
        resume_path: str | None = None
        if resume == "auto":
            if sync_dir is not None:
                restored = drive_sync.restore_checkpoint_from_sync(
                    run_dir or ckpt_dir,
                    ckpt_dir,
                    sync_dir,
                    metrics_jsonl=metrics_jsonl,
                    summary_json=summary_json,
                )
                if restored is not None:
                    resume_path = restored["path"]
                    if restored["source"] == "sync":
                        print(
                            f"[sync] restored checkpoint step {restored['step']} "
                            f"from {sync_dir} (metrics={restored['restored_metrics']}, "
                            f"summary={restored['restored_summary']})"
                        )
            if resume_path is None:
                search_dir = run_dir or ckpt_dir
                if search_dir is not None:
                    resume_path = ckpt_ops.find_latest(search_dir)
            if resume_path is None:
                print("[resume] no checkpoint found; starting fresh")
        else:
            resume_path = str(resume)
        if resume_path is not None:
            state = ckpt_ops.load_checkpoint(resume_path, map_location=device)
            saved_cfg = state.get("config")
            if saved_cfg != cfg.to_dict():
                raise ValueError(
                    f"checkpoint config mismatch in {resume_path}; refusing to resume"
                )
            if (
                manifest_hash is not None
                and state.get("manifest_hash") is not None
                and state.get("manifest_hash") != manifest_hash
            ):
                raise ValueError(
                    "checkpoint manifest_hash mismatch; refusing to resume"
                )
            if (
                tokenizer_hash is not None
                and state.get("tokenizer_hash") is not None
                and state.get("tokenizer_hash") != tokenizer_hash
            ):
                raise ValueError(
                    "checkpoint tokenizer_hash mismatch; refusing to resume"
                )
            if (
                state.get("total_steps") is not None
                and int(state["total_steps"]) != int(total_steps_scheduled)
            ):
                raise ValueError(
                    f"checkpoint total_steps {state['total_steps']} != "
                    f"{total_steps_scheduled}; refusing to resume"
                )
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            if scaler is not None and state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            _restore_rng(state.get("rng"), device)
            if data_loader is not None and state.get("data_state") is not None:
                data_state = state["data_state"]
                if (data_state.get("micro_batch"), data_state.get("grad_accum")) != (
                    micro_batch,
                    grad_accum,
                ):
                    data_loader.set_micro_batch(
                        int(data_state["micro_batch"]), int(data_state["grad_accum"])
                    )
                    micro_batch = data_loader.micro_batch
                    grad_accum = data_loader.grad_accum
                data_loader.load_state_dict(data_state)
            if data_loader is None and state.get("generator_state") is not None:
                generator.set_state(_cpu_byte_tensor(state["generator_state"]))
            start_step = int(state["step"])
            if start_step > steps:
                raise ValueError(
                    f"checkpoint step {start_step} is beyond stop step {steps}"
                )
            tokens_seen = int(state.get("tokens_seen", 0))
            best_val_loss = state.get("best_val_loss")
            overflow_count = int(state.get("overflow_count", 0))
            oom_events = list(state.get("oom_events", []))
            train_curve = list(state.get("train_curve", []))
            val_curve = list(state.get("val_curve", []))
            metrics_state = MetricsState(
                train_time_s=float(state.get("train_time_s", 0.0)),
                eval_time_s=float(state.get("eval_time_s", 0.0)),
                tokens_train=int(state.get("tokens_train", tokens_seen)),
                steps=int(state.get("completed_steps", start_step)),
            )
            last_eval_step = int(state.get("last_eval_step", start_step))
            last_eval_tokens = int(state.get("last_eval_tokens", tokens_seen))
            interval_state = state.get("interval_state") or {}
            if interval_state:
                interval_steps = int(interval_state.get("steps", 0))
                interval_tokens = int(interval_state.get("tokens", 0))
                interval_train_time = float(interval_state.get("train_time_s", 0.0))
                interval_ce_sum = float(interval_state.get("ce_sum", 0.0))
                interval_aux_sum = float(interval_state.get("aux_sum", 0.0))
                interval_aux_count = int(interval_state.get("aux_count", 0))
                interval_grad_sum = float(interval_state.get("grad_sum", 0.0))
                interval_nonfinite_grads = int(
                    interval_state.get("nonfinite_grads", 0)
                )
                interval_checkpoint_time = float(
                    interval_state.get("checkpoint_time_s", 0.0)
                )
            checkpoint_path_latest = resume_path
            print(
                f"[resume] loaded {resume_path} at step {start_step}/{total_steps_scheduled} "
                f"(tokens_seen {tokens_seen:,})"
            )

    def _checkpoint_state(completed_steps: int) -> dict:
        return {
            "format_version": ckpt_ops.FORMAT_VERSION,
            "config": cfg.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "rng": _rng_state(device),
            "step": int(completed_steps),
            "tokens_seen": int(tokens_seen),
            "best_val_loss": best_val_loss,
            "data_state": data_loader.state_dict() if data_loader is not None else None,
            "generator_state": (
                generator.get_state() if data_loader is None else None
            ),
            "total_steps": int(total_steps_scheduled),
            "train_time_s": float(metrics_state.train_time_s),
            "eval_time_s": float(metrics_state.eval_time_s),
            "tokens_train": int(metrics_state.tokens_train),
            "completed_steps": int(completed_steps),
            "overflow_count": int(overflow_count),
            "oom_events": list(oom_events),
            "train_curve": list(train_curve),
            "val_curve": list(val_curve),
            "last_eval_step": int(last_eval_step),
            "last_eval_tokens": int(last_eval_tokens),
            "interval_state": {
                "steps": int(interval_steps),
                "tokens": int(interval_tokens),
                "train_time_s": float(interval_train_time),
                "ce_sum": float(interval_ce_sum),
                "aux_sum": float(interval_aux_sum),
                "aux_count": int(interval_aux_count),
                "grad_sum": float(interval_grad_sum),
                "nonfinite_grads": int(interval_nonfinite_grads),
                "checkpoint_time_s": float(interval_checkpoint_time),
            },
            "tokenizer_hash": tokenizer_hash,
            "manifest_hash": manifest_hash,
            "dataset": dataset_desc,
            "tokenizer": tokenizer_desc,
            "git_commit": get_git_commit(),
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "timestamp": _now(),
        }

    def _metrics_offset() -> int | None:
        if metrics_jsonl and os.path.isfile(metrics_jsonl):
            return os.path.getsize(metrics_jsonl)
        return None

    def _sync_logs() -> None:
        if sync_dir is None:
            return
        drive_sync.sync_logs(sync_dir, metrics_jsonl, summary_json)

    def save_run_checkpoint(completed_steps: int, *, is_best: bool = False) -> str | None:
        nonlocal checkpoint_path_latest, last_save_wall
        if ckpt_dir is None:
            return None
        state = _checkpoint_state(completed_steps)
        if is_best:
            best_path = os.path.join(ckpt_dir, ckpt_ops.BEST_NAME)
            ckpt_ops.save_checkpoint(best_path, state)
            if sync_dir is not None:
                drive_sync.sync_weights_best_to_drive(
                    sync_dir, state, completed_steps, val_loss=best_val_loss
                )
                drive_sync.prune_sync_dir(
                    sync_dir,
                    keep_last=sync_keep_last,
                    max_bytes=sync_max_bytes,
                )
            return best_path
        path = os.path.join(ckpt_dir, f"step_{completed_steps}.pt")
        ckpt_ops.save_checkpoint(path, state)
        ckpt_ops.update_latest(ckpt_dir, path, completed_steps)
        checkpoint_path_latest = path
        if sync_dir is not None:
            drive_sync.sync_checkpoint_to_drive(
                path,
                sync_dir,
                completed_steps,
                metrics_offset=_metrics_offset(),
            )
            _sync_logs()
            drive_sync.prune_sync_dir(
                sync_dir, keep_last=sync_keep_last, max_bytes=sync_max_bytes
            )
        ckpt_ops.prune_checkpoints(
            run_dir or ckpt_dir, keep_last=keep_last, keep_best=keep_best
        )
        last_save_wall = time.time()
        return path

    def _paused_marker_folders() -> list[str]:
        folders: list[str] = []
        for folder in (run_dir or ckpt_dir, sync_dir):
            if folder and folder not in folders:
                folders.append(folder)
        return folders

    def _write_paused_marker(completed_steps: int, reason: str | None) -> None:
        payload = {
            "step": int(completed_steps),
            "reason": reason,
            "max_wallclock_min": max_wallclock_min,
            "tokens_seen": int(tokens_seen),
            "timestamp": _now(),
        }
        for folder in _paused_marker_folders():
            os.makedirs(folder, exist_ok=True)
            atomic_write_json(os.path.join(folder, ckpt_ops.PAUSED_NAME), payload)

    def _clear_paused_markers() -> None:
        for folder in _paused_marker_folders():
            path = os.path.join(folder, ckpt_ops.PAUSED_NAME)
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _summary(status: str) -> dict:
        val_loss = final_val if final_val is not None else float("nan")
        return {
            "config": cfg.to_dict(),
            "total_params": total_params,
            "active_params": active_params,
            "cache_elements_per_token_per_layer": (
                model.trf_blocks[0].att.cache_values_per_token()
            ),
            "kv_cache_bytes_at_context": kv_cache_bytes(
                model,
                cfg.context_length,
                bytes_per_value=(2 if precision == "fp16" else 4),
            ),
            "tokenizer_hash": tokenizer_hash,
            "manifest_hash": manifest_hash,
            "dataset": dataset_desc,
            "tokenizer": tokenizer_desc,
            "steps": int(steps),
            "total_steps_scheduled": int(total_steps_scheduled),
            "planned_tokens": int(
                total_steps_scheduled * micro_batch * grad_accum * cfg.context_length
            ),
            "eval_every": int(eval_every),
            "tokens_seen": int(tokens_seen),
            "final_val_loss": round(val_loss, 6)
            if math.isfinite(val_loss)
            else None,
            "final_val_ppl": round(math.exp(min(val_loss, 50.0)), 4)
            if math.isfinite(val_loss)
            else None,
            "elapsed_train_s": round(metrics_state.train_time_s, 3),
            "elapsed_eval_s": round(metrics_state.eval_time_s, 3),
            "peak_memory_allocated_bytes": int(last_peak_alloc),
            "peak_memory_reserved_bytes": int(last_peak_reserved),
            "versions": _versions(),
            "git_commit": get_git_commit(),
            "checkpoint_path": checkpoint_path_latest,
            "status": status,
            "paused": bool(paused),
            "pause_reason": pause_reason,
            "paused_step": int(paused_step) if paused else None,
            "precision": precision,
            "seed": int(seed),
            "micro_batch": int(micro_batch),
            "grad_accum": int(grad_accum),
            "overflow_count": int(overflow_count),
            "oom_events": list(oom_events),
            "attn_backends": _attn_backends(model),
        }

    progress_total_tokens = int(
        total_steps_scheduled * micro_batch * grad_accum * cfg.context_length
    )
    session_tokens = 0
    session_train_time = 0.0
    _clear_paused_markers()
    progress = tqdm(
        range(start_step, steps),
        desc=f"train {cfg.attn_impl}/{cfg.pos_encoding}",
        unit="step",
        dynamic_ncols=True,
        disable=not show_progress,
    )

    for step in progress:
        if pause_controller.requested and step > start_step:
            # Signal arrived between steps: checkpoint the completed steps.
            paused = True
            pause_reason = pause_controller.reason()
            completed_steps = step
            paused_step = int(step)
            break
        pre_data_state = None
        pre_gen_state = None
        while True:
            retry_oom = False
            pre_data_state = None
            pre_gen_state = None
            if data_loader is not None:
                pre_data_state = data_loader.state_dict()
            else:
                pre_gen_state = generator.get_state()
            step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            if data_loader is not None:
                if (data_loader.micro_batch, data_loader.grad_accum) != (
                    micro_batch,
                    grad_accum,
                ):
                    data_loader.set_micro_batch(micro_batch, grad_accum)
                micro_batches = data_loader.next_optimizer_step()
            else:
                micro_batches = [
                    get_batch(train_data, micro_batch, cfg.context_length, generator)
                    for _ in range(grad_accum)
                ]
            ce_sum = 0.0
            aux_sum = 0.0
            aux_count = 0
            autocast = _autocast_ctx(device, precision)
            try:
                for inputs, targets in micro_batches:
                    inputs, targets = inputs.to(device), targets.to(device)
                    with autocast:
                        logits = model(inputs)
                        ce_loss = F.cross_entropy(
                            logits.float().view(-1, cfg.vocab_size),
                            targets.view(-1),
                        )
                        aux_loss = model.last_aux_loss
                        aux_fp32 = None if aux_loss is None else aux_loss.float()
                        total_loss = (
                            ce_loss
                            if aux_fp32 is None
                            else ce_loss + cfg.aux_loss_coef * aux_fp32
                        )
                    loss = total_loss / grad_accum
                    if precision == "fp16":
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    ce_sum += float(ce_loss.detach().float().item())
                    if aux_fp32 is not None:
                        aux_sum += float(aux_fp32.detach().float().item())
                        aux_count += 1
            except Exception as exc:
                oom_types = tuple(
                    e
                    for e in (
                        getattr(torch, "OutOfMemoryError", None),
                        getattr(torch.cuda, "OutOfMemoryError", None),
                    )
                    if e is not None
                )
                is_oom = (
                    device.type == "cuda"
                    and bool(oom_types)
                    and isinstance(exc, oom_types)
                )
                if not is_oom:
                    raise
                torch.cuda.empty_cache()
                optimizer.zero_grad(set_to_none=True)
                if micro_batch <= 1:
                    raise
                new_micro, new_accum = halve_batch_shape(micro_batch, grad_accum)
                event = {
                    "type": "oom",
                    "step": step + 1,
                    "old_micro_batch": micro_batch,
                    "old_grad_accum": grad_accum,
                    "new_micro_batch": new_micro,
                    "new_grad_accum": new_accum,
                    "tokens_per_step": int(
                        new_micro * new_accum * cfg.context_length
                    ),
                    "timestamp": _now(),
                }
                print(
                    f"[oom] step {step + 1}: micro_batch {micro_batch} -> {new_micro}, "
                    f"grad_accum {grad_accum} -> {new_accum}"
                )
                oom_events.append(event)
                if logger is not None:
                    logger.log(event)
                micro_batch, grad_accum = new_micro, new_accum
                # Rewind data position so no batch/window is skipped.
                if data_loader is not None and pre_data_state is not None:
                    data_loader.load_state_dict(pre_data_state)
                    data_loader.set_micro_batch(micro_batch, grad_accum)
                elif pre_gen_state is not None:
                    generator.set_state(pre_gen_state)
                retry_oom = True
            if retry_oom:
                continue
            break

        step_time = time.perf_counter() - step_start
        step_tokens = micro_batch * grad_accum * cfg.context_length
        tokens_seen += step_tokens
        ce_mean = ce_sum / grad_accum
        aux_mean = (aux_sum / aux_count) if aux_count else None
        grad_norm_raw, skipped = optimizer_step_amp(
            model, optimizer, scaler, scheduler, grad_clip, precision
        )
        grad_norm_is_finite = math.isfinite(grad_norm_raw)
        grad_norm = grad_norm_raw if grad_norm_is_finite else 0.0
        if not grad_norm_is_finite:
            nonfinite_grad_count += 1
        if skipped:
            overflow_count += 1
        if step + 1 < steps:
            optimizer.zero_grad(set_to_none=True)
        lr_now = float(scheduler.get_last_lr()[0])

        metrics_state.add_train(step_time, step_tokens, 1)
        session_tokens += step_tokens
        session_train_time += step_time
        session_tok_s = session_tokens / max(session_train_time, 1e-9)
        remaining_tokens = max(0, progress_total_tokens - tokens_seen)
        eta_s = (
            remaining_tokens / session_tok_s
            if remaining_tokens > 0 and session_tok_s > 0
            else 0.0
        )
        eta_text = _format_eta(eta_s)
        interval_steps += 1
        interval_tokens += step_tokens
        interval_train_time += step_time
        interval_ce_sum += ce_mean
        if aux_mean is not None:
            interval_aux_sum += aux_mean
            interval_aux_count += 1
        interval_grad_sum += grad_norm
        interval_nonfinite_grads += 0 if grad_norm_is_finite else 1
        step_losses.append(ce_mean)

        progress.set_postfix(
            {
                "ce": f"{ce_mean:.4f}",
                "aux": "..." if aux_mean is None else f"{aux_mean:.4f}",
                "lr": f"{lr_now:.2e}",
                "gn": "nan" if not grad_norm_is_finite else f"{grad_norm:.2f}",
                "tokens": f"{tokens_seen}/{progress_total_tokens}",
                "tok/s": f"{session_tok_s:.1f}",
                "ETA": eta_text,
            },
            refresh=False,
        )
        grad_norm_log = grad_norm if grad_norm_is_finite else None
        if log_every > 0 and (step % log_every == 0 or step == steps - 1):
            train_curve.append(
                {
                    "step": step,
                    "ce": round(ce_mean, 4),
                    "aux": None if aux_mean is None else round(aux_mean, 4),
                    "lr": round(lr_now, 8),
                    "grad_norm": None
                    if grad_norm_log is None
                    else round(grad_norm_log, 4),
                }
            )
        if logger is not None and log_every > 0 and (step + 1) % log_every == 0:
            logger.log(
                {
                    "type": "train",
                    "step": step + 1,
                    "train_loss": ce_mean,
                    "aux_loss": aux_mean,
                    "lr": lr_now,
                    "grad_norm": grad_norm_log,
                    "tokens_seen": int(tokens_seen),
                    "tokens_per_s": round(
                        step_tokens / max(step_time, 1e-9), 1
                    ),
                    "timestamp": _now(),
                }
            )
        if log_every > 0 and (
            (step + 1) % log_every == 0 or step + 1 == steps
        ):
            print(
                f"[train] step {step + 1}/{total_steps_scheduled} | "
                f"loss {ce_mean:.4f} | lr {lr_now:.2e} | "
                f"tok/s {session_tok_s:.1f} | ETA {eta_text} | "
                f"tokens {tokens_seen}/{progress_total_tokens}",
                flush=True,
            )

        completed_steps = step + 1
        if completed_steps < steps and pause_controller.should_pause():
            # Finish the current step, then pause cleanly before eval/save.
            paused = True
            pause_reason = pause_controller.reason()
            paused_step = int(completed_steps)
            break
        need_eval = False
        if eval_every > 0 and completed_steps % eval_every == 0:
            need_eval = True
        if (
            eval_every_tokens > 0
            and tokens_seen - last_eval_tokens >= eval_every_tokens
        ):
            need_eval = True
        if completed_steps == steps:
            need_eval = True
        if need_eval and completed_steps != last_eval_step:
            eval_start = time.perf_counter()
            final_val = _eval_with_amp(
                model,
                cfg,
                device,
                precision=precision,
                eval_batches=eval_batches,
                micro_batch=micro_batch,
                val_data=val_data if data_loader is None else None,
                data_loader=data_loader,
                seed=seed + 2,
            )
            eval_time = time.perf_counter() - eval_start
            metrics_state.add_eval(eval_time)
            val_curve.append(
                {"step": completed_steps, "val_loss": round(final_val, 4)}
            )
            if best_val_loss is None or final_val < best_val_loss:
                best_val_loss = final_val
                if ckpt_dir is not None:
                    save_run_checkpoint(completed_steps, is_best=True)
            peak_alloc, peak_reserved = _peak_memory(device)
            last_peak_alloc, last_peak_reserved = peak_alloc, peak_reserved
            if logger is not None:
                step_time_mean = interval_train_time / max(interval_steps, 1)
                tok_per_s = interval_tokens / max(interval_train_time, 1e-9)
                logger.log(
                    {
                        "type": "eval",
                        "step": completed_steps,
                        "tokens_seen": int(tokens_seen),
                        "train_loss": interval_ce_sum / max(interval_steps, 1),
                        "aux_loss_mean": (
                            interval_aux_sum / interval_aux_count
                            if interval_aux_count
                            else None
                        ),
                        "val_loss": final_val,
                        "val_ppl": math.exp(min(final_val, 50.0)),
                        "lr": lr_now,
                        "grad_norm": (
                            interval_grad_sum
                            / max(interval_steps - interval_nonfinite_grads, 1)
                        )
                        if interval_steps > interval_nonfinite_grads
                        else None,
                        "step_time_s": step_time_mean,
                        "tokens_per_s": tok_per_s,
                        "eval_time_s": eval_time,
                        "peak_memory_allocated_bytes": peak_alloc,
                        "peak_memory_reserved_bytes": peak_reserved,
                        "expert_stats": _expert_stats_json(model),
                        "attn_backends": _attn_backends(model),
                        "overflow_count": int(overflow_count),
                        "checkpoint_time_s": float(interval_checkpoint_time),
                        "wall_time_s": time.perf_counter() - start_wall,
                        "timestamp": _now(),
                    }
                )
            _reset_peak_memory(device)
            last_eval_step = completed_steps
            last_eval_tokens = tokens_seen
            interval_steps = 0
            interval_tokens = 0
            interval_train_time = 0.0
            interval_ce_sum = 0.0
            interval_aux_sum = 0.0
            interval_aux_count = 0
            interval_grad_sum = 0.0
            interval_nonfinite_grads = 0
            interval_checkpoint_time = 0.0
            if summary_path is not None:
                write_summary_atomic(summary_path, _summary("running"))
            _sync_logs()
            progress.write(
                f"eval @ {completed_steps}: val loss {final_val:.4f}",
                file=sys.stderr,
            )

        if save_every_min and (time.time() - last_save_wall) >= save_every_min * 60.0:
            ckpt_start = time.perf_counter()
            save_run_checkpoint(completed_steps)
            interval_checkpoint_time += time.perf_counter() - ckpt_start

        if completed_steps % 100 == 0:
            _malloc_trim()

    progress.close()

    if paused:
        if ckpt_dir is not None:
            ckpt_start = time.perf_counter()
            save_run_checkpoint(completed_steps)
            interval_checkpoint_time += time.perf_counter() - ckpt_start
        _write_paused_marker(completed_steps, pause_reason)
        if summary_path is not None:
            write_summary_atomic(summary_path, _summary("paused"))
            _sync_logs()
        print(
            f"[paused] {pause_reason} at step {completed_steps}/"
            f"{total_steps_scheduled} | checkpoint + "
            f"{ckpt_ops.PAUSED_NAME} marker written | re-run to resume",
            flush=True,
        )

    if not paused and (final_val is None or last_eval_step != steps):
        eval_start = time.perf_counter()
        final_val = _eval_with_amp(
            model,
            cfg,
            device,
            precision=precision,
            eval_batches=eval_batches,
            micro_batch=micro_batch,
            val_data=val_data if data_loader is None else None,
            data_loader=data_loader,
            seed=seed + 2,
        )
        eval_time = time.perf_counter() - eval_start
        metrics_state.add_eval(eval_time)
        if not val_curve or val_curve[-1]["step"] != steps:
            val_curve.append({"step": steps, "val_loss": round(final_val, 4)})
        if best_val_loss is None or final_val < best_val_loss:
            best_val_loss = final_val
            if ckpt_dir is not None:
                save_run_checkpoint(steps, is_best=True)
        peak_alloc, peak_reserved = _peak_memory(device)
        last_peak_alloc, last_peak_reserved = peak_alloc, peak_reserved
        if logger is not None:
            step_time_mean = interval_train_time / max(interval_steps, 1)
            tok_per_s = interval_tokens / max(interval_train_time, 1e-9)
            logger.log(
                {
                    "type": "eval",
                    "step": steps,
                    "tokens_seen": int(tokens_seen),
                    "train_loss": interval_ce_sum / max(interval_steps, 1),
                    "aux_loss_mean": (
                        interval_aux_sum / interval_aux_count
                        if interval_aux_count
                        else None
                    ),
                    "val_loss": final_val,
                    "val_ppl": math.exp(min(final_val, 50.0)),
                    "lr": float(scheduler.get_last_lr()[0]),
                    "grad_norm": (
                            interval_grad_sum
                            / max(interval_steps - interval_nonfinite_grads, 1)
                        )
                        if interval_steps > interval_nonfinite_grads
                        else None,
                    "step_time_s": step_time_mean,
                    "tokens_per_s": tok_per_s,
                    "eval_time_s": eval_time,
                    "peak_memory_allocated_bytes": peak_alloc,
                    "peak_memory_reserved_bytes": peak_reserved,
                    "expert_stats": _expert_stats_json(model),
                    "attn_backends": _attn_backends(model),
                    "overflow_count": int(overflow_count),
                    "checkpoint_time_s": float(interval_checkpoint_time),
                    "wall_time_s": time.perf_counter() - start_wall,
                    "timestamp": _now(),
                }
            )
        _reset_peak_memory(device)
        last_eval_step = steps
        last_eval_tokens = tokens_seen

    if save_at_end and not paused and ckpt_dir is not None:
        ckpt_start = time.perf_counter()
        save_run_checkpoint(steps)
        interval_checkpoint_time += time.perf_counter() - ckpt_start

    if summary_path is not None and not paused:
        write_summary_atomic(
            summary_path,
            _summary("complete" if steps >= total_steps_scheduled else "running"),
        )
        _sync_logs()

    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        ckpt_ops.save_checkpoint(
            checkpoint_path, {"config": cfg.to_dict(), "model": model.state_dict()}
        )
        print(f"[model] checkpoint -> {checkpoint_path}")

    elapsed = time.perf_counter() - start_wall
    metrics = {
        "config": cfg.to_dict(),
        "total_params": total_params,
        "active_params": active_params,
        "kv_cache_bytes_at_context": kv_cache_bytes(model, cfg.context_length),
        "steps": int(total_steps_scheduled),
        "run_steps": int(steps),
        "batch_size": int(micro_batch),
        "micro_batch": int(micro_batch),
        "grad_accum": int(grad_accum),
        "lr": lr,
        "weight_decay": weight_decay,
        "beta2": beta2,
        "beta1": beta1,
        "lr_min_frac": lr_min_frac,
        "warmup_steps": lr_lambda.warmup_steps,
        "grad_clip": grad_clip,
        "precision": precision,
        "seed": seed,
        "device": str(device),
        "elapsed_s": round(elapsed, 2),
        "train_time_s": round(metrics_state.train_time_s, 3),
        "eval_time_s": round(metrics_state.eval_time_s, 3),
        "tokens_seen": tokens_seen,
        "tokens_per_s": round(metrics_state.tokens_per_s, 1),
        "overflow_count": int(overflow_count),
        "oom_events": list(oom_events),
        "attn_backends": _attn_backends(model),
        "train_curve": train_curve,
        "val_curve": val_curve,
        "step_losses": step_losses,
        "final_val_loss": round(final_val, 4) if final_val is not None else None,
        "paused": bool(paused),
        "pause_reason": pause_reason,
        "paused_step": int(paused_step) if paused else None,
        "torch_version": torch.__version__,
        "manifest_hash": manifest_hash,
        "tokenizer_hash": tokenizer_hash,
        "checkpoint_path": checkpoint_path_latest,
    }
    return metrics, model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--merges", type=int, default=1000)
    parser.add_argument(
        "--tokenizer-only",
        action="store_true",
        help="train/load the tokenizer and exit (no model training)",
    )
    parser.add_argument(
        "--retokenize",
        action="store_true",
        help="ignore cached tokenizer/ids and retrain them from the corpus",
    )

    # Training schedule / batching (paper defaults).
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument(
        "--micro-batch", "--batch-size", dest="micro_batch", type=int, default=8
    )
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--global-batch-tokens", type=int, default=131072)
    parser.add_argument("--total-tokens", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min-frac", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--compile", dest="compile_model", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-every-tokens", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=64)
    parser.add_argument("--eval-tokens", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)

    # Sharded data loader.
    parser.add_argument("--data-manifest", default=None)
    parser.add_argument(
        "--data-manifests",
        default=None,
        help="comma-separated ordered chunk manifests for ChunkedBatchLoader",
    )
    parser.add_argument("--verify-shards", action="store_true", default=True)
    parser.add_argument("--no-verify-shards", dest="verify_shards", action="store_false")

    # Checkpointing / resume / logging.
    parser.add_argument("--run-dir", default="results/runs/default")
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--save-every-min", type=float, default=10.0)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--keep-best", type=int, default=1)
    parser.add_argument(
        "--max-wallclock-min",
        type=float,
        default=None,
        help=(
            "pause after N wall-clock minutes: finish the current step, write a "
            "full checkpoint and a PAUSED marker, then exit with code 0 "
            "(re-run to resume). SIGTERM/SIGINT pause the same way."
        ),
    )
    parser.add_argument(
        "--state-root",
        default=None,
        help=(
            "persistent state root; when --sync-dir is omitted the run syncs to "
            "<state-root>/runs/<run name> (Kaggle: /kaggle/working/state)"
        ),
    )
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument(
        "--save-at-end",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--metrics-jsonl", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument(
        "--sync-dir",
        default=None,
        help="Drive/persistent mirror of the run dir (atomic checkpoint/log sync)",
    )
    parser.add_argument("--sync-keep-last", type=int, default=2)
    parser.add_argument(
        "--sync-max-gb",
        type=float,
        default=3.7,
        help="byte cap for the sync dir per run in GiB (0 = no cap)",
    )

    # Model architecture.
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-kv-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=21)
    parser.add_argument("--drop-rate", type=float, default=0.0)
    parser.add_argument(
        "--norm",
        choices=["rmsnorm", "layernorm"],
        default="rmsnorm",
        help="normalization type for block and final norms",
    )
    parser.add_argument("--qkv-bias", action="store_true")
    parser.add_argument("--pos", choices=["learned", "rope"], default="rope")
    parser.add_argument("--rope-base", type=float, default=10_000.0)
    parser.add_argument("--attn", choices=["mha", "gqa", "mla"], default="gqa")
    parser.add_argument(
        "--attn-kernel", choices=["sdpa", "manual"], default="sdpa"
    )
    parser.add_argument(
        "--kv-lora-rank",
        type=int,
        default=None,
        help="MLA latent width (default: emb_dim // 4)",
    )
    parser.add_argument(
        "--qk-rope-head-dim",
        type=int,
        default=None,
        help="MLA decoupled rope slice (default: half a head, rounded to even)",
    )
    parser.add_argument(
        "--mla-kv-norm",
        action="store_true",
        help="apply RMSNorm to the MLA compressed latent c_kv",
    )
    parser.add_argument("--n-experts", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--expert-inner-dim", type=int, default=3120)
    parser.add_argument(
        "--moe-dispatch", choices=["sorted", "loop"], default="sorted"
    )
    parser.add_argument(
        "--expert-stats",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--out", default=None, help="metrics JSON path")
    parser.add_argument("--ckpt", default=None, help="legacy checkpoint path")
    args = parser.parse_args(argv)
    args.batch_size = args.micro_batch
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    if args.precision == "fp16" and device.type != "cuda":
        raise SystemExit(
            "--precision fp16 requires --device cuda; use --precision fp32 on CPU"
        )
    micro_batch = int(args.micro_batch)
    data_seed = args.seed if args.data_seed is None else args.data_seed
    loader = None
    manifest_hash = None
    tokenizer_hash = None
    dataset_desc = None
    tokenizer_desc = None
    train_data = val_data = None
    vocab_size = None
    data_loader_arg = None

    if getattr(args, "data_manifests", None):
        if args.data_manifest:
            raise SystemExit("pass either --data-manifest or --data-manifests, not both")
        chunk_paths = [p.strip() for p in args.data_manifests.split(",") if p.strip()]
        if not chunk_paths:
            raise SystemExit("--data-manifests is empty")
        chunk_manifests = [
            ShardManifest.from_file(path, verify=args.verify_shards)
            for path in chunk_paths
        ]
        vocab_size = chunk_manifests[0].vocab_size
        grad_accum = derive_grad_accum(
            micro_batch,
            args.grad_accum,
            args.global_batch_tokens,
            args.context_length,
        )
        loader = ChunkedBatchLoader(
            chunk_manifests,
            context_length=args.context_length,
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            seed=data_seed,
            verify=False,
        )
        manifest_hash = loader.manifest_hash
        first_manifest = chunk_manifests[0].data
        tokenizer_hash = first_manifest.get("tokenizer_hash")
        dataset_desc = (
            f"{first_manifest.get('dataset')}:{first_manifest.get('dataset_config')}"
        )
        tokenizer_desc = first_manifest.get("tokenizer", "hf")
        data_loader_arg = loader
    elif args.data_manifest:
        manifest = ShardManifest.from_file(
            args.data_manifest, verify=args.verify_shards
        )
        vocab_size = manifest.vocab_size
        manifest_hash = manifest.manifest_hash
        tokenizer_hash = manifest.data.get("tokenizer_hash")
        dataset_desc = (
            f"{manifest.data.get('dataset')}:{manifest.data.get('dataset_config')}"
        )
        tokenizer_desc = manifest.data.get("tokenizer", "hf")
        grad_accum = derive_grad_accum(
            micro_batch,
            args.grad_accum,
            args.global_batch_tokens,
            args.context_length,
        )
        loader = ShardedBatchLoader(
            manifest,
            context_length=args.context_length,
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            seed=data_seed,
            verify=False,
        )
        data_loader_arg = loader
    else:
        text = load_text(args.data, args.max_chars)
        tag = corpus_tag(text, args.merges)
        vocab_cache = os.path.join("artifacts", f"tokenizer_{tag}.json")
        ids_cache = os.path.join("artifacts", f"ids_{tag}.npy")
        ids = get_token_ids(
            text,
            args.merges,
            vocab_cache,
            ids_cache,
            force_retrain=args.retokenize,
        )
        vocab_size = max(ids) + 1
        print(f"[data] {len(ids)} tokens | vocab size {vocab_size}")
        if args.tokenizer_only:
            print(f"[tokenizer] vocab -> {vocab_cache}")
            print(
                f"[tokenizer] merges -> {vocab_cache.replace('.json', '_merges.json')}"
            )
            print(f"[tokenizer] token ids -> {ids_cache}")
            return
        train_data, val_data = split_ids(ids, args.context_length)
        print(
            f"[data] train tokens {len(train_data):,} | val tokens {len(val_data):,}"
        )
        grad_accum = derive_grad_accum(
            micro_batch,
            args.grad_accum,
            args.global_batch_tokens,
            args.context_length,
        )
        dataset_desc = f"corpus:{args.data}"
        tokenizer_desc = f"repo-bpe:{args.merges}"
        tokenizer_hash = corpus_tag(text, args.merges)

    cfg = build_config(args, vocab_size)
    print(f"[config] {cfg}")
    print(
        f"[batch] micro_batch={micro_batch} grad_accum={grad_accum} "
        f"tokens/step={micro_batch * grad_accum * args.context_length}"
    )

    steps = args.steps
    if steps is None:
        if args.total_tokens and args.total_tokens > 0:
            steps = int(
                math.ceil(
                    args.total_tokens
                    / (micro_batch * grad_accum * args.context_length)
                )
            )
        else:
            steps = 200
    eval_batches = args.eval_batches
    if args.eval_tokens and args.eval_tokens > 0:
        eval_batches = int(
            math.ceil(args.eval_tokens / (micro_batch * args.context_length))
        )

    run_dir = args.run_dir
    sync_dir = args.sync_dir
    run_name = os.path.basename(os.path.normpath(run_dir)) or "run"
    if sync_dir is None:
        state_root = args.state_root
        if state_root is None and storage.detect_backend() == "kaggle":
            state_root = storage.default_state_root("kaggle")
        if state_root is not None:
            sync_dir = storage.run_sync_dir(state_root, run_name)
    ckpt_dir = args.ckpt_dir or os.path.join(run_dir, ckpt_ops.CHECKPOINT_DIRNAME)
    metrics_jsonl = args.metrics_jsonl or os.path.join(run_dir, "metrics.jsonl")
    summary_json = args.summary_json or os.path.join(run_dir, "summary.json")

    print(
        f"[run] dir={run_dir} steps={steps} resume={args.resume} "
        f"precision={args.precision} tokens/step="
        f"{micro_batch * grad_accum * args.context_length} "
        f"sync={sync_dir} max_wallclock_min={args.max_wallclock_min}"
    )
    pause_controller = PauseController(args.max_wallclock_min).install()
    try:
        metrics, _ = train_model(
            cfg,
            train_data,
            val_data,
            steps=steps,
            batch_size=micro_batch,
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            lr=args.lr,
            lr_min_frac=args.lr_min_frac,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            beta1=args.beta1,
            beta2=args.beta2,
            grad_clip=args.grad_clip,
            eval_every=args.eval_every,
            eval_batches=eval_batches,
            seed=args.seed,
            device=device,
            log_every=args.log_every,
            checkpoint_path=args.ckpt,
            precision=args.precision,
            data_loader=data_loader_arg,
            data_seed=data_seed,
            eval_every_tokens=args.eval_every_tokens,
            compile_model=args.compile_model,
            save_every_min=args.save_every_min,
            keep_last=args.keep_last,
            keep_best=args.keep_best,
            run_dir=run_dir,
            ckpt_dir=ckpt_dir,
            resume=args.resume,
            metrics_jsonl=metrics_jsonl,
            summary_json=summary_json,
            manifest_hash=manifest_hash,
            tokenizer_hash=tokenizer_hash,
            dataset_desc=dataset_desc,
            tokenizer_desc=tokenizer_desc,
            save_at_end=args.save_at_end,
            total_tokens=args.total_tokens or None,
            sync_dir=sync_dir,
            sync_keep_last=args.sync_keep_last,
            sync_max_bytes=int(args.sync_max_gb * 1024**3)
            if args.sync_max_gb > 0
            else 0,
            max_wallclock_min=args.max_wallclock_min,
            pause_controller=pause_controller,
        )
    finally:
        pause_controller.restore()

    out_path = args.out
    if out_path is None:
        out_path = os.path.join(
            "results",
            f"{cfg.pos_encoding}_{cfg.attn_impl}_e{cfg.n_experts}"
            f"_k{cfg.top_k}_s{args.seed}.json",
        )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if metrics.get("paused"):
        print(
            f"[paused] step {metrics.get('paused_step')}/"
            f"{metrics.get('steps')} | {metrics.get('pause_reason')} | "
            f"PAUSED marker written; re-run the same command to resume "
            f"(elapsed {metrics['elapsed_s']}s)"
        )
        print(f"[paused] metrics -> {out_path}")
    else:
        print(
            f"[done] final val loss {metrics['final_val_loss']:.4f} | "
            f"{metrics['tokens_per_s']:,} tok/s | {metrics['elapsed_s']}s"
        )
        print(f"[done] metrics -> {out_path}")


if __name__ == "__main__":
    main()