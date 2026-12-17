import math

import torch

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel
from src.train import (
    build_param_groups,
    get_batch,
    load_text,
    parse_args,
    split_ids,
    train_model,
)


def test_load_text_reads_directory_sorted(tmp_path):
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    assert load_text(str(tmp_path)) == "alpha\n\nbeta"


def test_load_text_reads_single_file(tmp_path):
    path = tmp_path / "one.txt"
    path.write_text("solo", encoding="utf-8")
    assert load_text(str(path)) == "solo"


def test_get_batch_shifts_targets_by_one():
    data = torch.arange(50)
    generator = torch.Generator().manual_seed(0)
    inputs, targets = get_batch(data, batch_size=2, context_length=8, generator=generator)

    assert inputs.shape == targets.shape == (2, 8)
    for row in range(2):
        assert torch.equal(targets[row, :-1], inputs[row, 1:])


def test_split_ids_keeps_everything():
    train, val = split_ids(list(range(100)), context_length=8, val_fraction=0.1)
    assert len(train) + len(val) == 100
    assert int(train[-1]) == 89
    assert int(val[0]) == 90


def test_training_smoke_run():
    cfg = GPTConfig(
        vocab_size=64,
        context_length=8,
        emb_dim=16,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="mha",
        expert_inner_dim=None,
    )
    data = torch.randint(0, 64, (128,))
    metrics, model = train_model(
        cfg,
        data[:100],
        data[100:],
        steps=2,
        batch_size=2,
        lr=1e-3,
        weight_decay=0.0,
        grad_clip=1.0,
        eval_every=1,
        eval_batches=1,
        seed=0,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
    )

    assert math.isfinite(metrics["final_val_loss"])
    assert metrics["total_params"] > 0
    assert metrics["tokens_seen"] == 2 * 2 * cfg.context_length
    assert metrics["beta2"] == 0.95
    assert len(model.trf_blocks) == 1


def test_pretraining_defaults():
    args = parse_args([])
    assert args.drop_rate == 0.0
    assert args.weight_decay == 0.1
    assert args.beta2 == 0.95
    assert args.norm == "rmsnorm"
    assert GPTConfig().drop_rate == 0.0


def test_parameter_group_partition():
    cfg = GPTConfig(
        vocab_size=64,
        context_length=8,
        emb_dim=16,
        n_heads=2,
        n_kv_heads=2,
        n_layers=2,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="mha",
        expert_inner_dim=32,
    )
    model = GPTModel(cfg)
    decay_group, no_decay_group = build_param_groups(model, weight_decay=0.1)
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    all_ids = {id(p) for p in model.parameters()}
    decay_ids = {id(p) for p in decay_group["params"]}
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    assert decay_ids.isdisjoint(no_decay_ids)
    assert decay_ids | no_decay_ids == all_ids

    decay_names = {
        name for name, p in model.named_parameters() if id(p) in decay_ids
    }
    no_decay_names = {
        name for name, p in model.named_parameters() if id(p) in no_decay_ids
    }
    assert "trf_blocks.0.att.out_proj.weight" in decay_names
    assert "final_norm.scale" in no_decay_names
    assert "tok_emb.weight" in no_decay_names
    assert any(name.endswith(".bias") for name in no_decay_names)
    assert all(not name.endswith(".bias") for name in decay_names)
    assert not any(
        name.endswith(".bias")
        or name.startswith("tok_emb")
        or ".norm" in name
        or "final_norm" in name
        for name in decay_names
    )

    moe_cfg = GPTConfig(
        vocab_size=64,
        context_length=8,
        emb_dim=16,
        n_heads=2,
        n_kv_heads=2,
        n_layers=1,
        drop_rate=0.0,
        pos_encoding="rope",
        attn_impl="mha",
        n_experts=4,
        top_k=2,
        expert_inner_dim=32,
    )
    moe = GPTModel(moe_cfg)
    decay_moe = {
        name
        for name, p in moe.named_parameters()
        if any(p is q for q in build_param_groups(moe, 0.1)[0]["params"])
    }
    assert "trf_blocks.0.ff.router.gate.weight" in decay_moe