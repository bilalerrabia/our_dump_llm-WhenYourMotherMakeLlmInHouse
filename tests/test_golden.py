"""Golden forward regression: fp32 logits must match tests/golden/*.npy.

Stored weights isolate the forward math from later initialization changes; the
metadata also records the fixed model/input seeds used by scripts/make_golden.py.
"""

import json
from pathlib import Path

import numpy as np
import torch

from src.LLM_arch.config import GPTConfig
from src.LLM_arch.model import GPTModel

GOLDEN = Path(__file__).resolve().parent / "golden"


def test_golden_files_present():
    meta = json.loads((GOLDEN / "configs.json").read_text())
    assert set(meta["variants"]) == {
        "dense_mha", "dense_gqa", "dense_mla", "moe_mha", "moe_gqa", "moe_mla"
    }
    for name in meta["variants"]:
        assert (GOLDEN / f"{name}.npy").exists()
        assert (GOLDEN / f"{name}_weights.npz").exists()
    assert (GOLDEN / "input.npy").exists()


def test_golden_logits_match_training_forward():
    meta = json.loads((GOLDEN / "configs.json").read_text())
    input_ids = torch.from_numpy(np.load(GOLDEN / "input.npy")).long()
    for name, entry in meta["variants"].items():
        cfg = GPTConfig(**entry["config"])
        model = GPTModel(cfg).eval()
        weights = np.load(GOLDEN / f"{name}_weights.npz")
        state = {key: torch.from_numpy(weights[key]) for key in weights.files}
        model.load_state_dict(state)
        with torch.no_grad():
            logits = model(input_ids).float()
        expected = torch.from_numpy(np.load(GOLDEN / f"{name}.npy"))
        assert logits.dtype == torch.float32
        assert logits.shape == expected.shape
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)


def test_golden_dispatch_loop_matches_sorted_forward():
    """Golden logits also hold when the reference loop dispatch is selected."""
    meta = json.loads((GOLDEN / "configs.json").read_text())
    input_ids = torch.from_numpy(np.load(GOLDEN / "input.npy")).long()
    for name, entry in meta["variants"].items():
        if not name.startswith("moe_"):
            continue
        cfg_dict = dict(entry["config"])
        cfg_dict["moe_dispatch"] = "loop"
        cfg = GPTConfig(**cfg_dict)
        model = GPTModel(cfg).eval()
        weights = np.load(GOLDEN / f"{name}_weights.npz")
        state = {key: torch.from_numpy(weights[key]) for key in weights.files}
        model.load_state_dict(state)
        with torch.no_grad():
            logits = model(input_ids).float()
        expected = torch.from_numpy(np.load(GOLDEN / f"{name}.npy"))
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)