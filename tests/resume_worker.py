"""Subprocess worker used by the exact-resume test."""

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.LLM_arch.config import GPTConfig
from src.sharded_data import ShardManifest, ShardedBatchLoader
from src.train import train_model


def main():
    manifest_path = sys.argv[1]
    run_dir = sys.argv[2]
    metrics_out = sys.argv[3]
    model_out = sys.argv[4]
    steps = int(sys.argv[5])
    stop_step = int(sys.argv[6])
    resume = sys.argv[7]
    manifest = ShardManifest.from_file(manifest_path)
    loader = ShardedBatchLoader(
        manifest, context_length=8, micro_batch=2, grad_accum=2, seed=123, verify=False
    )
    cfg = GPTConfig(
        vocab_size=manifest.vocab_size,
        context_length=8,
        emb_dim=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="gqa",
        attn_kernel="sdpa",
        expert_inner_dim=32,
    )
    metrics, model = train_model(
        cfg,
        data_loader=loader,
        steps=steps,
        micro_batch=2,
        grad_accum=2,
        lr=1e-3,
        lr_min_frac=0.1,
        warmup_steps=3,
        weight_decay=0.0,
        beta1=0.9,
        beta2=0.95,
        grad_clip=1.0,
        eval_every=0,
        eval_batches=2,
        seed=123,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
        precision="fp32",
        run_dir=run_dir,
        resume=resume,
        save_every_min=0.0,
        keep_last=3,
        keep_best=1,
        save_at_end=True,
        stop_step=(None if stop_step == 0 else stop_step),
        manifest_hash=manifest.manifest_hash,
        tokenizer_hash=manifest.data["tokenizer_hash"],
        dataset_desc="synthetic",
        tokenizer_desc="hf",
    )
    with open(metrics_out, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "final_val_loss": metrics["final_val_loss"],
                "tokens_seen": metrics["tokens_seen"],
                "steps": metrics["steps"],
                "run_steps": metrics["run_steps"],
            },
            handle,
        )
    torch.save(model.state_dict(), model_out)


if __name__ == "__main__":
    main()