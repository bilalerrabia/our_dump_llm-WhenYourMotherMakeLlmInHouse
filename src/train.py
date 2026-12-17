"""Tiny training/eval harness for GPTModel.

Examples:
    uv run python src/train.py --steps 200 --pos rope --attn mha
    uv run python src/train.py --attn gqa --n-kv-heads 2
    uv run python src/train.py --n-experts 4 --top-k 2

The first run trains a small BPE tokenizer on the corpus and caches both the
vocabulary and the encoded token ids under artifacts/. Later runs reuse them.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import (
    GPTModel,
    active_param_count,
    kv_cache_bytes,
    param_count,
)
from src.corpus import load_corpus
from src.tokenizer import Tokenizer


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
            logits.view(-1, logits.size(-1)), targets.view(-1)
        ).item()
    model.train()
    return total / batches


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
        kv_lora_rank=args.kv_lora_rank,
        qk_rope_head_dim=args.qk_rope_head_dim,
        mla_kv_norm=args.mla_kv_norm,
        n_experts=args.n_experts,
        top_k=args.top_k,
        aux_loss_coef=args.aux_loss_coef,
        expert_inner_dim=args.expert_inner_dim,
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


def train_model(
    cfg: GPTConfig,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    eval_every: int,
    eval_batches: int,
    seed: int,
    device: torch.device,
    log_every: int = 20,
    show_progress: bool = True,
    checkpoint_path: str | None = None,
    beta2: float = 0.95,
) -> tuple[dict, GPTModel]:
    torch.manual_seed(seed)
    model = GPTModel(cfg).to(device)

    total_params = param_count(model)
    active_params = active_param_count(model)
    print(
        f"[model] total params {total_params:,} | active {active_params:,} "
        f"| attn={cfg.attn_impl} pos={cfg.pos_encoding} "
        f"experts={cfg.n_experts} top_k={cfg.top_k}"
    )

    optimizer = torch.optim.AdamW(
        build_param_groups(model, weight_decay),
        lr=lr,
        betas=(0.9, beta2),
    )
    warmup = max(1, steps // 20)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    generator = torch.Generator().manual_seed(seed + 1)

    train_curve: list[dict] = []
    val_curve: list[dict] = []
    tokens_seen = 0
    start_time = time.time()

    progress = tqdm(
        range(steps),
        desc=f"train {cfg.attn_impl}/{cfg.pos_encoding}",
        unit="step",
        dynamic_ncols=True,
        disable=not show_progress,
    )
    for step in progress:
        inputs, targets = get_batch(
            train_data, batch_size, cfg.context_length, generator
        )
        inputs, targets = inputs.to(device), targets.to(device)

        logits = model(inputs)
        ce_loss = F.cross_entropy(
            logits.view(-1, cfg.vocab_size), targets.view(-1)
        )
        aux_loss = model.last_aux_loss
        total_loss = (
            ce_loss if aux_loss is None else ce_loss + cfg.aux_loss_coef * aux_loss
        )

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        tokens_seen += inputs.numel()
        aux_value = None if aux_loss is None else float(aux_loss.detach())
        progress.set_postfix(
            ce=f"{ce_loss.item():.4f}",
            aux="--" if aux_value is None else f"{aux_value:.4f}",
            total=f"{float(total_loss.detach()):.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
            refresh=False,
        )
        if step % log_every == 0 or step == steps - 1:
            train_curve.append(
                {
                    "step": step,
                    "ce": round(ce_loss.item(), 4),
                    "aux": None if aux_value is None else round(aux_value, 4),
                    "total": round(float(total_loss.detach()), 4),
                }
            )

        if eval_every > 0 and (step + 1) % eval_every == 0:
            val_loss = evaluate(
                model,
                val_data,
                batch_size,
                cfg.context_length,
                eval_batches,
                device,
                seed + 2,
            )
            val_curve.append({"step": step + 1, "val_loss": round(val_loss, 4)})
            progress.write(f"eval @ {step + 1}: val loss {val_loss:.4f}", file=sys.stderr)

    progress.close()

    elapsed = time.time() - start_time
    final_val = evaluate(
        model,
        val_data,
        batch_size,
        cfg.context_length,
        eval_batches,
        device,
        seed + 2,
    )
    if not val_curve or val_curve[-1]["step"] != steps:
        val_curve.append({"step": steps, "val_loss": round(final_val, 4)})

    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, checkpoint_path)
        print(f"[model] checkpoint -> {checkpoint_path}")

    metrics = {
        "config": cfg.to_dict(),
        "total_params": total_params,
        "active_params": active_params,
        "kv_cache_bytes_at_context": kv_cache_bytes(model, cfg.context_length),
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "beta2": beta2,
        "grad_clip": grad_clip,
        "seed": seed,
        "device": str(device),
        "elapsed_s": round(elapsed, 2),
        "tokens_seen": tokens_seen,
        "tokens_per_s": round(tokens_seen / max(elapsed, 1e-9), 1),
        "train_curve": train_curve,
        "val_curve": val_curve,
        "final_val_loss": round(final_val, 4),
        "torch_version": torch.__version__,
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

    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-every", type=int, default=20)

    parser.add_argument("--context-length", type=int, default=128)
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

    parser.add_argument("--out", default=None, help="metrics JSON path")
    parser.add_argument("--ckpt", default=None, help="checkpoint path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)

    text = load_text(args.data, args.max_chars)
    tag = corpus_tag(text, args.merges)
    vocab_cache = os.path.join("artifacts", f"tokenizer_{tag}.json")
    ids_cache = os.path.join("artifacts", f"ids_{tag}.npy")

    ids = get_token_ids(
        text, args.merges, vocab_cache, ids_cache, force_retrain=args.retokenize
    )
    vocab_size = max(ids) + 1
    print(f"[data] {len(ids)} tokens | vocab size {vocab_size}")

    if args.tokenizer_only:
        print(f"[tokenizer] vocab -> {vocab_cache}")
        print(f"[tokenizer] merges -> {vocab_cache.replace('.json', '_merges.json')}")
        print(f"[tokenizer] token ids -> {ids_cache}")
        return

    train_data, val_data = split_ids(ids, args.context_length)
    print(
        f"[data] train tokens {len(train_data):,} | val tokens {len(val_data):,}"
    )

    cfg = build_config(args, vocab_size)
    print(f"[config] {cfg}")

    metrics, _ = train_model(
        cfg,
        train_data,
        val_data,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        beta2=args.beta2,
        grad_clip=args.grad_clip,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        seed=args.seed,
        device=device,
        log_every=args.log_every,
        checkpoint_path=args.ckpt,
    )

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

    print(
        f"[done] final val loss {metrics['final_val_loss']:.4f} | "
        f"{metrics['tokens_per_s']:,} tok/s | {metrics['elapsed_s']}s"
    )
    print(f"[done] metrics -> {out_path}")


if __name__ == "__main__":
    main()