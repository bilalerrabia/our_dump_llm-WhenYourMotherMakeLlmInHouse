"""Stage 7A tests: device/dtype-safe resume of RNG and generator state."""

import random

import numpy as np
import pytest
import torch

from src import checkpoint as ckpt_ops
from src.LLM_arch.config import GPTConfig
from src.train import (
    _cpu_byte_tensor,
    _restore_rng,
    _rng_state,
    train_model,
)


def _tiny_cfg():
    return GPTConfig(
        vocab_size=64,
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


def _numpy_state_as_tensor(state, *, use_cuda=False):
    name, keys, pos, has_gauss, cached = state
    tensor = torch.as_tensor(np.asarray(keys, dtype=np.int64))
    if use_cuda and torch.cuda.is_available():
        tensor = tensor.to(device="cuda")
    return (name, tensor, pos, has_gauss, cached)


def _python_state_as_lists(state):
    if isinstance(state, tuple):
        return [_python_state_as_lists(item) for item in state]
    return state


def _hostile_tensor(tensor, *, use_cuda=False):
    if not torch.is_tensor(tensor):
        return tensor
    tensor = tensor.detach()
    if use_cuda and torch.cuda.is_available():
        # Reproduces the Colab T4 failure: map_location=device turns saved
        # CPU ByteTensors into CUDA tensors.
        return tensor.to(device="cuda")
    # CPU-only simulation of a non-ByteTensor (the old set_rng_state rejects
    # the dtype with "RNG state must be a torch.ByteTensor").
    return tensor.to(dtype=torch.int64)


def _simulate_non_cpu_checkpoint(state, *, use_cuda=False):
    """Make saved CPU RNG state arrive as a non-CPU-like tensor/container."""
    hostile = dict(state)
    rng = state.get("rng")
    if isinstance(rng, dict):
        new_rng = dict(rng)
        if new_rng.get("torch") is not None:
            new_rng["torch"] = _hostile_tensor(
                new_rng["torch"], use_cuda=use_cuda
            )
        if new_rng.get("cuda") is not None:
            new_rng["cuda"] = [
                _hostile_tensor(item, use_cuda=use_cuda)
                for item in new_rng["cuda"]
            ]
        if new_rng.get("numpy") is not None:
            new_rng["numpy"] = _numpy_state_as_tensor(
                new_rng["numpy"], use_cuda=use_cuda
            )
        if new_rng.get("python") is not None:
            new_rng["python"] = _python_state_as_lists(new_rng["python"])
        hostile["rng"] = new_rng
    if hostile.get("generator_state") is not None:
        hostile["generator_state"] = _hostile_tensor(
            hostile["generator_state"], use_cuda=use_cuda
        )
    return hostile


def test_restore_rng_accepts_hostile_dtype_and_containers():
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    torch.randn(3)
    np.random.rand(3)
    random.random()
    saved = _rng_state(torch.device("cpu"))
    expected_torch = torch.randn(10)
    expected_numpy = np.random.rand(10)
    expected_python = tuple(random.random() for _ in range(5))

    bad_torch = saved["torch"].to(torch.int64)
    with pytest.raises(TypeError, match="ByteTensor"):
        torch.set_rng_state(bad_torch)
    with pytest.raises(TypeError):
        random.setstate(_python_state_as_lists(saved["python"]))

    hostile = _simulate_non_cpu_checkpoint(
        {"rng": saved}, use_cuda=False
    )["rng"]
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    torch.randn(4)
    np.random.rand(4)
    random.random()
    _restore_rng(hostile, torch.device("cpu"))
    assert torch.equal(torch.randn(10), expected_torch)
    assert np.array_equal(np.random.rand(10), expected_numpy)
    assert tuple(random.random() for _ in range(5)) == expected_python


def test_cpu_byte_tensor_normalizes_generator_state():
    generator = torch.Generator().manual_seed(88)
    state = generator.get_state()
    expected = torch.randn(4, generator=generator)
    restored = torch.Generator()
    with pytest.raises(TypeError):
        restored.set_state(state.to(torch.int64))
    restored.set_state(_cpu_byte_tensor(state.to(torch.int64)))
    assert torch.equal(torch.randn(4, generator=restored), expected)


def test_restore_rng_sets_each_cuda_device_with_cpu_bytes(monkeypatch):
    torch.manual_seed(0)
    saved = _rng_state(torch.device("cpu"))
    states = [saved["torch"], saved["torch"].to(torch.int64), saved["torch"]]
    calls = []

    def fake_set_rng_state(state, device):
        calls.append((state, device))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_rng_state", fake_set_rng_state)
    _restore_rng({"cuda": states}, torch.device("cuda"))
    assert len(calls) == 2
    for index, (state, device) in enumerate(calls):
        assert state.device.type == "cpu"
        assert state.dtype == torch.uint8
        assert state.is_contiguous()
        assert device == torch.device("cuda", index)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA tensor simulation requires CUDA"
)
def test_restore_rng_accepts_cuda_mapped_checkpoint(tmp_path):
    torch.manual_seed(321)
    torch.cuda.manual_seed_all(654)
    torch.randn(3)
    torch.randn(3, device="cuda")
    saved_rng = _rng_state(torch.device("cuda"))
    expected_torch = torch.randn(8)
    expected_cuda = torch.randn(8, device="cuda")
    saved_generator = torch.Generator().manual_seed(88)
    saved_gen_state = saved_generator.get_state()
    expected_gen = torch.randn(5, generator=saved_generator)

    path = tmp_path / "ckpt.pt"
    ckpt_ops.save_checkpoint(
        str(path), {"rng": saved_rng, "generator_state": saved_gen_state}
    )
    mapped = ckpt_ops.load_checkpoint(str(path), map_location=torch.device("cuda"))
    assert mapped["rng"]["torch"].is_cuda
    assert all(state.is_cuda for state in mapped["rng"]["cuda"])
    assert mapped["generator_state"].is_cuda
    with pytest.raises(TypeError, match="ByteTensor"):
        torch.set_rng_state(mapped["rng"]["torch"])
    with pytest.raises(TypeError):
        torch.cuda.set_rng_state(mapped["rng"]["cuda"][0], 0)
    with pytest.raises(TypeError):
        torch.Generator().set_state(mapped["generator_state"])

    torch.manual_seed(999)
    torch.cuda.manual_seed_all(999)
    _restore_rng(mapped["rng"], torch.device("cuda"))
    assert torch.equal(torch.randn(8), expected_torch)
    assert torch.equal(torch.randn(8, device="cuda"), expected_cuda)
    restored_generator = torch.Generator()
    restored_generator.set_state(_cpu_byte_tensor(mapped["generator_state"]))
    assert torch.equal(torch.randn(5, generator=restored_generator), expected_gen)


def test_resume_matches_uninterrupted_with_hostile_rng_state(
    tmp_path, monkeypatch
):
    cfg = _tiny_cfg()
    data = torch.randint(
        0, 64, (400,), generator=torch.Generator().manual_seed(5)
    )
    common = dict(
        steps=6,
        micro_batch=2,
        grad_accum=2,
        lr=1e-3,
        lr_min_frac=0.1,
        warmup_steps=2,
        weight_decay=0.0,
        grad_clip=1.0,
        eval_every=0,
        eval_batches=1,
        seed=123,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
        precision="fp32",
        save_every_min=0.0,
        keep_last=3,
        keep_best=1,
        save_at_end=True,
    )

    full_metrics, full_model = train_model(
        cfg,
        data[:300],
        data[300:],
        run_dir=str(tmp_path / "full"),
        resume="none",
        **common,
    )
    first_metrics, _ = train_model(
        cfg,
        data[:300],
        data[300:],
        run_dir=str(tmp_path / "split"),
        resume="none",
        stop_step=3,
        **common,
    )
    assert first_metrics["run_steps"] == 3
    assert first_metrics["steps"] == 6

    real_load = ckpt_ops.load_checkpoint
    loaded_calls = []

    def hostile_load(path, map_location="cpu"):
        loaded_calls.append((str(path), map_location))
        state = real_load(path, map_location=map_location)
        return _simulate_non_cpu_checkpoint(state, use_cuda=False)

    monkeypatch.setattr(ckpt_ops, "load_checkpoint", hostile_load)

    resumed_metrics, resumed_model = train_model(
        cfg,
        data[:300],
        data[300:],
        run_dir=str(tmp_path / "split"),
        resume="auto",
        **common,
    )
    assert loaded_calls, "resume did not load the checkpoint"
    combined = first_metrics["step_losses"] + resumed_metrics["step_losses"]
    assert len(combined) == len(full_metrics["step_losses"]) == 6
    for got, expected in zip(combined, full_metrics["step_losses"]):
        assert got == pytest.approx(expected, abs=1e-12)
    full_state = full_model.state_dict()
    resumed_state = resumed_model.state_dict()
    for name, tensor in full_state.items():
        assert torch.equal(tensor, resumed_state[name]), name