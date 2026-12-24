"""Stage 8 tests: wall-clock/signal pause-resume, storage backends, Kaggle state I/O."""

from __future__ import annotations

import argparse
import ast
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from colab import launch, sweep
from kaggle_tools import monitor as kaggle_monitor
from kaggle_tools import run_pair as run_pair_mod
from kaggle_tools.upload_data import upload_chunk_dataset
from src import checkpoint as ckpt_ops
from src import kaggle_state, storage
from src import train as train_mod
from src.data_format import FORMAT_VERSION, atomic_write_json, write_shard
from src.LLM_arch.config import GPTConfig
from src.sharded_data import ShardManifest, ShardedBatchLoader
from src.train import PauseController, parse_args as train_parse_args, train_model

ROOT = Path(__file__).resolve().parent.parent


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


def _make_manifest_dir(root: Path, train_tokens: int = 12000, val_tokens: int = 2000):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train = rng.integers(0, 64, size=train_tokens)
    val = rng.integers(0, 64, size=val_tokens)
    train[::97] = 63
    meta = write_shard(str(root / "train_0000.bin"), train, "uint16")
    val_meta = write_shard(str(root / "val.bin"), val, "uint16")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "vocab_size": 64,
        "eos_token_id": 63,
        "tokenizer": "hf",
        "tokenizer_hash": "b" * 64,
        "dataset": "synthetic",
        "dataset_config": "tiny",
        "split": "train",
        "seed": 123,
        "shard_tokens": train_tokens,
        "target_train_tokens": train_tokens,
        "target_val_tokens": val_tokens,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "shards": [{"path": "train_0000.bin", **meta}],
        "val_shard": {"path": "val.bin", **val_meta},
        "status": "complete",
        "resume_state": {
            "docs_seen": 1,
            "last_doc_id": "d0",
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        },
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    manifest_path = root / "manifest.json"
    atomic_write_json(str(manifest_path), manifest)
    return str(manifest_path), manifest


# ---------------------------------------------------------------------------
# Storage abstraction


def test_storage_detects_kaggle_and_discovers_chunk_manifest(tmp_path, monkeypatch):
    kaggle_working = tmp_path / "kaggle_working"
    kaggle_input = tmp_path / "kaggle_input"
    kaggle_working.mkdir()
    chunk = kaggle_input / "our-llm-data-chunk-000"
    chunk.mkdir(parents=True)
    manifest = chunk / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    (chunk / "train_0000.bin").write_bytes(b"\x00\x01")
    other = kaggle_input / "other-dataset"
    other.mkdir()
    (other / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(storage, "KAGGLE_WORKING", str(kaggle_working))
    monkeypatch.setattr(storage, "KAGGLE_INPUT", str(kaggle_input))
    monkeypatch.setattr(storage, "COLAB_DRIVE", str(tmp_path / "no_drive"))

    assert storage.detect_backend(env={}) == "kaggle"
    resolved = storage.resolve_storage(env={})
    assert resolved.backend == "kaggle"
    assert resolved.state_root == "/kaggle/working/state"
    assert resolved.work_root == "/kaggle/working/work"
    assert resolved.data_manifest == str(manifest)
    assert resolved.input_roots == (str(kaggle_input),)
    assert resolved.run_state_dir("r1") == "/kaggle/working/state/runs/r1"
    assert resolved.run_work_dir("r1") == "/kaggle/working/work/runs/r1"


def test_state_root_option_replaces_drive_root_in_launcher_and_train(tmp_path):
    state = tmp_path / "state"
    work = tmp_path / "work"
    args = launch.parse_args(
        ["--run-name", "demo", "--state-root", str(state), "--work-dir", str(work)]
    )
    assert args.run_dir == str(work / "runs" / "demo")
    assert args.sync_dir == str(state / "runs" / "demo")
    assert args.log_file == str(state / "runs" / "demo" / "train.log")

    train_args = train_parse_args(
        ["--state-root", str(state), "--max-wallclock-min", "12.5"]
    )
    assert train_args.state_root == str(state)
    assert train_args.max_wallclock_min == 12.5
    assert train_args.save_every_min == 10.0
    assert train_args.keep_last == 2

    with pytest.raises(ValueError, match="not both"):
        launch.parse_args(
            [
                "--run-name",
                "demo",
                "--state-root",
                str(state),
                "--drive-root",
                str(tmp_path / "drive"),
            ]
        )


def test_sweep_uses_state_root_and_resolves_data_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "KAGGLE_WORKING", str(tmp_path / "nope"))
    monkeypatch.setattr(storage, "KAGGLE_INPUT", str(tmp_path / "nope_in"))
    monkeypatch.setattr(storage, "COLAB_DRIVE", str(tmp_path / "nope_drive"))
    manifest_path, _ = _make_manifest_dir(tmp_path / "data")
    payload = sweep.sweep(
        sweep.parse_args(
            [
                "--runs",
                "moe:gqa2_mla224:gqa:123",
                "--state-root",
                str(tmp_path / "state"),
                "--work-dir",
                str(tmp_path / "work"),
                "--data-manifest",
                manifest_path,
                "--expert-inner-dim",
                "32",
                "--dry-run",
            ]
        )
    )
    row = payload["runs"][0]
    assert row["sync_dir"] == str(tmp_path / "state" / "runs" / row["run"])
    assert row["run_dir"] == str(tmp_path / "work" / "runs" / row["run"])


# ---------------------------------------------------------------------------
# Wall-clock pause and exact resume


def _train_kwargs(loader, **overrides):
    kwargs = dict(
        data_loader=loader,
        steps=4,
        micro_batch=2,
        grad_accum=2,
        lr=1e-3,
        lr_min_frac=0.1,
        warmup_steps=2,
        weight_decay=0.0,
        grad_clip=1.0,
        eval_every=2,
        eval_batches=1,
        seed=7,
        device=torch.device("cpu"),
        log_every=1,
        show_progress=False,
        precision="fp32",
        save_every_min=0.0,
        keep_last=2,
        keep_best=1,
        save_at_end=True,
    )
    kwargs.update(overrides)
    return kwargs


def test_wallclock_pause_then_resume_equals_uninterrupted_run(tmp_path):
    manifest_path, manifest = _make_manifest_dir(tmp_path / "data")
    manifest_obj = ShardManifest.from_file(manifest_path)
    cfg = _tiny_cfg()
    meta = dict(
        manifest_hash=manifest_obj.manifest_hash,
        tokenizer_hash=manifest["tokenizer_hash"],
        dataset_desc="synthetic:tiny",
        tokenizer_desc="hf",
    )

    def make_loader():
        return ShardedBatchLoader(
            manifest_obj, context_length=8, micro_batch=2, grad_accum=2, seed=7,
            verify=False,
        )

    full_metrics, full_model = train_model(
        cfg,
        run_dir=str(tmp_path / "full"),
        resume="none",
        **_train_kwargs(make_loader(), **meta),
    )
    assert full_metrics["paused"] is False
    assert len(full_metrics["step_losses"]) == 4

    run_dir = tmp_path / "split"
    sync_dir = tmp_path / "state"
    # max_wallclock_min=1e-6 -> deadline already expired: finishes step 1, pauses.
    first_metrics, _ = train_model(
        cfg,
        run_dir=str(run_dir),
        resume="none",
        sync_dir=str(sync_dir),
        max_wallclock_min=1e-6,
        **_train_kwargs(make_loader(), **meta),
    )
    assert first_metrics["paused"] is True
    assert first_metrics["paused_step"] == 1
    assert first_metrics["steps"] == 4
    assert len(first_metrics["step_losses"]) == 1
    assert first_metrics["final_val_loss"] is None

    marker = run_dir / ckpt_ops.PAUSED_NAME
    assert marker.is_file()
    marker_payload = json.loads(marker.read_text())
    assert marker_payload["step"] == 1
    assert "max_wallclock_min" in marker_payload["reason"]
    assert (sync_dir / ckpt_ops.PAUSED_NAME).is_file()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "paused"
    assert summary["paused"] is True
    assert summary["paused_step"] == 1
    assert (run_dir / "checkpoints" / "step_1.pt").is_file()
    assert (sync_dir / "checkpoints" / "step_1.pt").is_file()
    state = ckpt_ops.load_checkpoint(str(run_dir / "checkpoints" / "step_1.pt"))
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "data_state"):
        assert key in state
    assert state["step"] == 1
    assert state["data_state"] is not None
    assert state["rng"]["torch"] is not None
    assert state["rng"]["numpy"] is not None
    assert state["rng"]["python"] is not None

    resumed_metrics, resumed_model = train_model(
        cfg,
        run_dir=str(run_dir),
        resume="auto",
        sync_dir=str(sync_dir),
        **_train_kwargs(make_loader(), **meta),
    )
    assert resumed_metrics["paused"] is False
    assert resumed_metrics["tokens_seen"] == full_metrics["tokens_seen"]
    assert resumed_metrics["final_val_loss"] == pytest.approx(
        full_metrics["final_val_loss"], abs=1e-6
    )
    assert not marker.exists()
    assert not (sync_dir / ckpt_ops.PAUSED_NAME).exists()
    summary2 = json.loads((run_dir / "summary.json").read_text())
    assert summary2["status"] == "complete"

    combined = first_metrics["step_losses"] + resumed_metrics["step_losses"]
    assert len(combined) == len(full_metrics["step_losses"]) == 4
    for got, expected in zip(combined, full_metrics["step_losses"]):
        assert got == pytest.approx(expected, abs=1e-12)
    full_state = full_model.state_dict()
    resumed_state = resumed_model.state_dict()
    for key in full_state:
        assert torch.allclose(full_state[key], resumed_state[key], atol=1e-6, rtol=0), key


def test_pause_controller_injected_clock_and_manual_request():
    now = [100.0]
    controller = PauseController(1.0, clock=lambda: now[0])
    assert not controller.should_pause()
    now[0] += 61.0
    assert controller.wallclock_expired()
    assert controller.should_pause()
    assert "max_wallclock_min" in controller.reason()

    other = PauseController(None)
    assert not other.should_pause()
    other.request(signal.SIGTERM)
    assert other.should_pause()
    assert other.reason() == "signal(SIGTERM)"


def _sigterm_cli_args(manifest_path: str, run_dir: Path, sync_dir: Path, out: Path, steps: int):
    return [
        sys.executable,
        "-u",
        "-m",
        "src.train",
        "--data-manifest",
        manifest_path,
        "--run-dir",
        str(run_dir),
        "--sync-dir",
        str(sync_dir),
        "--resume",
        "auto",
        "--attn",
        "gqa",
        "--n-kv-heads",
        "2",
        "--emb-dim",
        "64",
        "--n-heads",
        "4",
        "--n-layers",
        "2",
        "--expert-inner-dim",
        "64",
        "--context-length",
        "16",
        "--micro-batch",
        "8",
        "--grad-accum",
        "1",
        "--global-batch-tokens",
        "0",
        "--steps",
        str(steps),
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--eval-every",
        "0",
        "--eval-batches",
        "1",
        "--log-every",
        "1",
        "--save-every-min",
        "0",
        "--max-wallclock-min",
        "5",
        "--seed",
        "7",
        "--out",
        str(out),
    ]


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_sigterm_and_sigint_pause_cleanly_exit_zero(tmp_path, signum):
    manifest_path, _ = _make_manifest_dir(tmp_path / "data", 30000, 2000)
    run_dir = tmp_path / "run"
    sync_dir = tmp_path / "state"
    log_path = tmp_path / f"stdout_{signum.name}.log"
    out = tmp_path / f"metrics_{signum.name}.json"
    cmd = _sigterm_cli_args(manifest_path, run_dir, sync_dir, out, steps=80)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    with open(log_path, "wb") as stdout_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=stdout_file,
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.time() + 60
        text = ""
        while time.time() < deadline and proc.poll() is None:
            if log_path.exists():
                text = log_path.read_text(encoding="utf-8", errors="replace")
                if "[train] step " in text:
                    break
            time.sleep(0.005)
        assert "[train] step " in text, (
            f"child never logged a train line; rc={proc.poll()} output:\n{text[-3000:]}"
        )
        os.kill(proc.pid, signum)
        returncode = proc.wait(timeout=60)
        text = log_path.read_text(encoding="utf-8", errors="replace")
    assert returncode == 0, f"expected clean pause exit 0, got {returncode}\n{text[-2000:]}"
    assert "[paused]" in text
    marker = run_dir / ckpt_ops.PAUSED_NAME
    assert marker.is_file(), f"no PAUSED marker; output:\n{text[-2000:]}"
    payload = json.loads(marker.read_text())
    assert payload["step"] >= 1
    assert signum.name in (payload["reason"] or "")
    assert (sync_dir / ckpt_ops.PAUSED_NAME).is_file()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "paused"
    assert summary["paused"] is True
    assert summary["paused_step"] == payload["step"]
    latest = ckpt_ops.find_latest(str(run_dir))
    assert latest is not None
    state = ckpt_ops.load_checkpoint(latest)
    assert state["step"] == payload["step"]
    assert state["optimizer"] and state["scheduler"] is not None
    assert state["data_state"] is not None
    assert out.is_file()
    metrics = json.loads(out.read_text())
    assert metrics["paused"] is True
    assert metrics["paused_step"] == payload["step"]


# ---------------------------------------------------------------------------
# Kaggle state push / pull with a mocked API


class FakeKaggleApi:
    def __init__(self):
        self.datasets: dict[str, dict[str, bytes]] = {}
        self.calls: list[tuple] = []
        self.versions: list[tuple] = []
        self.allow_list = True

    def dataset_list(self, user=None, search=None, **kwargs):
        if not self.allow_list:
            raise RuntimeError("list disabled")
        self.calls.append(("dataset_list", user, search))
        return [
            SimpleNamespace(ref=ref)
            for ref in sorted(self.datasets)
            if ref.endswith("/" + str(search)) or str(search) in ref
        ]

    def _read_folder(self, folder):
        metadata_path = os.path.join(folder, "dataset-metadata.json")
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        files = {}
        for dirpath, _dirnames, filenames in os.walk(folder):
            for name in filenames:
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, folder)
                if rel == "dataset-metadata.json":
                    continue
                with open(full, "rb") as handle:
                    files[rel] = handle.read()
        return metadata, files

    def dataset_create_new(self, folder, public=False, quiet=False, **kwargs):
        self.calls.append(("dataset_create_new", folder, public))
        metadata, files = self._read_folder(folder)
        assert metadata["isPrivate"] is True
        ref = metadata["id"]
        assert public is False
        assert ref not in self.datasets
        self.datasets[ref] = files
        return SimpleNamespace(ref=ref)

    def dataset_create_version(self, folder, version_notes, quiet=False, **kwargs):
        self.calls.append(("dataset_create_version", folder, version_notes))
        metadata, files = self._read_folder(folder)
        ref = metadata["id"]
        assert ref in self.datasets
        self.datasets[ref] = files
        self.versions.append((ref, version_notes))
        return SimpleNamespace(ref=ref)

    def dataset_download_files(self, dataset, path=None, unzip=False, quiet=True, **kwargs):
        self.calls.append(("dataset_download_files", dataset, unzip))
        if dataset not in self.datasets:
            raise RuntimeError(f"404 dataset {dataset}")
        for rel, data in self.datasets[dataset].items():
            dst = os.path.join(path, rel)
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            with open(dst, "wb") as handle:
                handle.write(data)


def _seed_state(state_root: Path, run_name: str, step: int = 7, extra_step: int | None = 6):
    run_state = state_root / "runs" / run_name
    ckpt_dir = run_state / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if extra_step is not None:
        old = ckpt_dir / f"step_{extra_step}.pt"
        ckpt_ops.save_checkpoint(str(old), {"step": extra_step, "model": {}})
    latest = ckpt_dir / f"step_{step}.pt"
    ckpt_ops.save_checkpoint(str(latest), {"step": step, "model": {"w": torch.ones(2)}})
    ckpt_ops.update_latest(str(ckpt_dir), str(latest), step)
    ckpt_ops.save_checkpoint(
        str(ckpt_dir / ckpt_ops.BEST_NAME),
        {"step": step, "model": {"w": torch.ones(2)}, "weights_only": True},
    )
    (run_state / "metrics.jsonl").write_text(
        json.dumps({"type": "train", "step": 1}) + "\n", encoding="utf-8"
    )
    (run_state / "summary.json").write_text(
        json.dumps({"status": "paused", "tokens_seen": 1234}), encoding="utf-8"
    )
    (run_state / "train.log").write_text(
        "[train] step 1/10 | loss 1.2345\n", encoding="utf-8"
    )
    (run_state / "sync_state.json").write_text(
        json.dumps({"step": step}), encoding="utf-8"
    )
    return run_state


def test_push_and_pull_state_roundtrip_with_mocked_api(tmp_path):
    state_root = tmp_path / "state_a"
    run_state = _seed_state(state_root, "my_run", step=7, extra_step=6)
    fake = FakeKaggleApi()
    original_metrics = (run_state / "metrics.jsonl").read_bytes()
    original_ckpt = (run_state / "checkpoints" / "step_7.pt").read_bytes()

    pushed = kaggle_state.push_state(
        str(state_root), "my_run", username="tester", api=fake
    )
    assert pushed["created"] is True
    assert pushed["dataset"] == "tester/our-llm-state-my-run"
    assert pushed["step"] == 7
    assert pushed["total_bytes"] > 0
    assert fake.calls[0][0] == "dataset_list"
    assert fake.calls[1][0] == "dataset_create_new"
    assert fake.calls[1][2] is False
    stored = fake.datasets["tester/our-llm-state-my-run"]
    # Flat Kaggle upload: files sit at dataset root (dirs are skipped by the API).
    assert "step_7.pt" in stored
    assert "step_6.pt" not in stored  # only ONE full checkpoint
    for rel in (
        "best.pt",
        "latest.json",
        "metrics.jsonl",
        "summary.json",
        "train.log",
        "state_manifest.json",
    ):
        assert rel in stored, rel
    manifest = json.loads(stored["state_manifest.json"].decode())
    assert manifest["step"] == 7
    assert manifest["files"]["metrics.jsonl"]["size"] == len(original_metrics)
    assert len(manifest["files"]["metrics.jsonl"]["sha256"]) == 64

    # Pull into a fresh state root (simulates a new Kaggle session).
    state_root_b = tmp_path / "state_b"
    pulled = kaggle_state.pull_state(
        str(state_root_b), "my_run", username="tester", api=fake
    )
    assert pulled["status"] == "pulled"
    assert pulled["verified"] is True
    assert pulled["step"] == 7
    restored = state_root_b / "runs" / "my_run"
    assert (restored / "checkpoints" / "step_7.pt").read_bytes() == original_ckpt
    assert (restored / "metrics.jsonl").read_bytes() == original_metrics
    assert (restored / "checkpoints" / "best.pt").is_file()
    assert (restored / "summary.json").is_file()
    assert (restored / "train.log").is_file()
    assert (restored / "checkpoints" / "latest.json").is_file()
    assert ckpt_ops.find_latest(str(restored)) == str(
        restored / "checkpoints" / "step_7.pt"
    )

    # Second push creates a new version of the existing dataset.
    ckpt_ops.save_checkpoint(
        str(run_state / "checkpoints" / "step_8.pt"),
        {"step": 8, "model": {}},
    )
    ckpt_ops.update_latest(
        str(run_state / "checkpoints"), str(run_state / "checkpoints" / "step_8.pt"), 8
    )
    pushed2 = kaggle_state.push_state(
        str(state_root), "my_run", username="tester", api=fake
    )
    assert pushed2["created"] is False
    assert pushed2["step"] == 8
    assert len(fake.versions) == 1
    stored2 = fake.datasets["tester/our-llm-state-my-run"]
    assert "step_8.pt" in stored2
    assert "step_7.pt" not in stored2


def test_push_state_size_check_and_secret_population(tmp_path):
    state_root = tmp_path / "state"
    _seed_state(state_root, "big_run")
    fake = FakeKaggleApi()
    with pytest.raises(kaggle_state.StateSizeError):
        kaggle_state.push_state(
            str(state_root), "big_run", username="tester", api=fake, max_bytes=10
        )
    assert not fake.datasets
    dry = kaggle_state.stage_run_state(
        str(state_root), "big_run", str(tmp_path / "stage")
    )
    assert dry["manifest"]["total_bytes"] > 0
    with pytest.raises(kaggle_state.StateSizeError):
        kaggle_state.stage_run_state(
            str(state_root), "big_run", str(tmp_path / "stage2"), max_bytes=10
        )

    env: dict = {}
    summary = kaggle_state.apply_kaggle_secrets(
        env,
        secrets_getter=lambda name: {
            "KAGGLE_USERNAME": "tester",
            "KAGGLE_KEY": "secret-key",
        }.get(name),
    )
    assert summary["KAGGLE_USERNAME"] and summary["KAGGLE_KEY"]
    assert env["KAGGLE_USERNAME"] == "tester"
    assert env["KAGGLE_KEY"] == "secret-key"
    assert len(kaggle_state.dataset_slug("a very long " + "x" * 80)) <= 50
    assert kaggle_state.dataset_slug("Moe MLA gqa2_mla224 s123") == (
        "our-llm-state-moe-mla-gqa2-mla224-s123"
    )


def test_pull_state_missing_and_verification_failure(tmp_path):
    fake = FakeKaggleApi()
    missing = kaggle_state.pull_state(
        str(tmp_path / "state"),
        "nope",
        username="tester",
        api=fake,
        missing_ok=True,
    )
    assert missing["status"] == "missing"
    with pytest.raises(kaggle_state.StateNotFoundError):
        kaggle_state.pull_state(
            str(tmp_path / "state"), "nope", username="tester", api=fake
        )

    state_root = tmp_path / "state_a"
    _seed_state(state_root, "tamper")
    kaggle_state.push_state(
        str(state_root), "tamper", username="tester", api=fake
    )
    stored = fake.datasets["tester/our-llm-state-tamper"]
    stored["metrics.jsonl"] = stored["metrics.jsonl"] + b"tampered\n"
    with pytest.raises(kaggle_state.StateVerificationError, match="size mismatch|sha256"):
        kaggle_state.pull_state(
            str(tmp_path / "state_b"), "tamper", username="tester", api=fake
        )


def test_upload_chunk_dataset_with_mocked_api(tmp_path):
    chunk_dir = tmp_path / "chunk_000"
    manifest_path, manifest = _make_manifest_dir(chunk_dir, 1000, 200)
    fake = FakeKaggleApi()
    result = upload_chunk_dataset(
        str(chunk_dir), username="tester", api=fake, state_root=str(tmp_path / "state")
    )
    assert result["created"] is True
    assert result["dataset"] == "tester/our-llm-data-chunk-000"
    assert result["input_manifest"] == "/kaggle/input/our-llm-data-chunk-000/manifest.json"
    stored = fake.datasets[result["dataset"]]
    assert set(stored) == {"manifest.json", "train_0000.bin", "val.bin"}
    assert json.loads(stored["manifest.json"])["train_tokens"] == manifest["train_tokens"]


# ---------------------------------------------------------------------------
# run_pair


def test_run_pair_dry_run_specs_assign_gpus_and_own_dirs(tmp_path):
    manifest_path, _ = _make_manifest_dir(tmp_path / "data")
    args = run_pair_mod.parse_args(
        [
            "--specs",
            "moe:gqa2_mla224:gqa:123",
            "moe:gqa2_mla224:mla:123",
            "--state-root",
            str(tmp_path / "state"),
            "--work-dir",
            str(tmp_path / "work"),
            "--data-manifest",
            manifest_path,
            "--max-wallclock-min",
            "33",
            "--sweep-flags",
            "--context-length 8 --emb-dim 32 --n-heads 4 --n-layers 1 "
            "--micro-batch 2 --grad-accum 1 --global-batch-tokens 0 "
            "--expert-inner-dim 32 --tiny-experts 2 1 --precision fp32 "
            "--device cpu --eval-every 0 --eval-batches 1 --log-every 1 "
            "--save-every-min 0",
            "--dry-run",
        ]
    )
    payload = run_pair_mod.run_pair(args)
    assert payload["dry_run"] is True
    jobs = payload["runs"]
    assert len(jobs) == 2
    assert [job["gpu"] for job in jobs] == [0, 1]
    assert [job["env"]["CUDA_VISIBLE_DEVICES"] for job in jobs] == ["0", "1"]
    assert jobs[0]["name"] != jobs[1]["name"]
    assert jobs[0]["sync_dir"] != jobs[1]["sync_dir"]
    assert jobs[0]["log_file"] != jobs[1]["log_file"]
    for job in jobs:
        assert job["run_dir"].startswith(str(tmp_path / "work" / "runs"))
        assert job["sync_dir"].startswith(str(tmp_path / "state" / "runs"))
        cmd = job["command"]
        assert cmd[cmd.index("--max-wallclock-min") + 1] == "33.0"
        assert cmd[cmd.index("--data-manifest") + 1] == manifest_path
        assert cmd[cmd.index("--resume") + 1] == "auto"
        assert "-u" in cmd
        assert cmd[cmd.index("--run-dir") + 1] == job["run_dir"]
        assert cmd[cmd.index("--sync-dir") + 1] == job["sync_dir"]


def test_run_pair_config_runs_two_tiny_cpu_jobs_and_reports_errors(tmp_path):
    manifest_path, _ = _make_manifest_dir(tmp_path / "data")
    work = tmp_path / "work"
    state = tmp_path / "state"
    common = [
        "--data-manifest",
        manifest_path,
        "--attn",
        "gqa",
        "--n-kv-heads",
        "2",
        "--emb-dim",
        "32",
        "--n-heads",
        "4",
        "--n-layers",
        "1",
        "--expert-inner-dim",
        "32",
        "--context-length",
        "8",
        "--micro-batch",
        "2",
        "--grad-accum",
        "1",
        "--global-batch-tokens",
        "0",
        "--steps",
        "2",
        "--precision",
        "fp32",
        "--device",
        "cpu",
        "--eval-every",
        "0",
        "--eval-batches",
        "1",
        "--log-every",
        "1",
        "--save-every-min",
        "0",
        "--seed",
        "7",
    ]
    config = {
        "common_args": common,
        "runs": [
            {"name": "pair_a", "args": ["--out", str(tmp_path / "a.json")]},
            {"name": "pair_b", "args": ["--out", str(tmp_path / "b.json")]},
        ],
    }
    config_path = tmp_path / "pair.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    payload = run_pair_mod.run_pair(
        run_pair_mod.parse_args(
            [
                "--config",
                str(config_path),
                "--state-root",
                str(state),
                "--work-dir",
                str(work),
                "--max-wallclock-min",
                "5",
            ]
        )
    )
    assert payload["returncode"] == 0
    assert payload["failures"] == []
    for row in payload["runs"]:
        assert row["returncode"] == 0
        assert row["status"] == "complete"
        assert Path(row["log_file"]).is_file()
        log_text = Path(row["log_file"]).read_text(encoding="utf-8")
        assert "[train] step 2/2" in log_text
        assert (Path(row["sync_dir"]) / "summary.json").is_file()
        assert (Path(row["run_dir"]) / "checkpoints" / "step_2.pt").is_file()
    assert (work / "pair_summary.json").is_file()

    # A failing child is reported and makes the pair exit non-zero.
    failing_config = {
        "common_args": common,
        "runs": [
            {"name": "ok_run", "args": ["--out", str(tmp_path / "c.json")]},
            {
                "name": "bad_run",
                "args": ["--precision", "fp16", "--device", "cpu"],
            },
        ],
    }
    failing_path = tmp_path / "pair_fail.json"
    failing_path.write_text(json.dumps(failing_config), encoding="utf-8")
    failed = run_pair_mod.run_pair(
        run_pair_mod.parse_args(
            [
                "--config",
                str(failing_path),
                "--state-root",
                str(tmp_path / "state2"),
                "--work-dir",
                str(tmp_path / "work2"),
                "--max-wallclock-min",
                "5",
            ]
        )
    )
    assert failed["returncode"] == 1
    assert failed["failures"] == ["bad_run"]
    by_name = {row["name"]: row for row in failed["runs"]}
    assert by_name["ok_run"]["returncode"] == 0
    assert by_name["bad_run"]["returncode"] != 0
    assert "fp16" in Path(by_name["bad_run"]["log_file"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Kaggle notebook and monitor


def test_kaggle_notebook_idempotent_setup_pull_run_pair_push_monitor():
    notebook = json.loads(
        (ROOT / "kaggle_tools" / "run.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    code_sources = [
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    ]
    assert code_sources
    for source in code_sources:
        ast.parse(source)
    joined = "\n".join(code_sources)
    all_text = "\n".join("".join(cell["source"]) for cell in cells)
    for needle in (
        "requirements-colab.txt",
        "kaggle_secrets",
        "UserSecretsClient",
        "/kaggle/working/state",
        "/kaggle/input",
        "pull_state.py",
        "run_pair.py",
        "push_state.py",
        "--max-wallclock-min",
        "print_last_train_lines",
        "upload_data.py",
    ):
        assert needle in all_text, needle
    assert "pip install torch" not in joined
    assert "uv " not in joined
    assert 'if not (REPO_DIR / ".git").exists()' in joined
    assert '".staging"' in joined
    setup_cell = next(s for s in code_sources if "requirements-colab.txt" in s)
    assert "STATE_ROOT" in setup_cell and "mkdir" in setup_cell
    assert '[sys.executable, "-m", "pip", "install"' in setup_cell
    monitor_cell = next(s for s in code_sources if "print_last_train_lines" in s)
    assert ", 5)" in monitor_cell
    pull_cell = next(
        s for s in code_sources if "pull_state.py" in s and "run_names" in s
    )
    assert "--missing-ok" in pull_cell
    push_cell = next(
        s for s in code_sources if "push_state.py" in s and "push_errors" in s
    )
    assert "--state-root" in push_cell
    train_cell = next(
        s for s in code_sources if "run_pair.py" in s and "RUN_SPECS" in s
    )
    assert "--specs" in train_cell and "MAX_WALLCLOCK_MIN" in train_cell


def test_kaggle_monitor_prints_last_five_plain_train_lines(tmp_path, capsys):
    log_path = tmp_path / "train.log"
    lines = ["# header", "[launch] start", "progress 10%\r[weird]"]
    for step in range(1, 9):
        lines.append(
            f"[train] step {step}/8 | loss 1.{step} | lr 1e-3 | tok/s 10.0 | ETA 00:00:01 | tokens {step}"
        )
        lines.append("tqdm-noise\r")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    got = kaggle_monitor.last_train_lines(str(log_path), 5)
    assert len(got) == 5
    assert [line.split()[2] for line in got] == [
        "4/8", "5/8", "6/8", "7/8", "8/8"
    ]
    printed = kaggle_monitor.print_last_train_lines(str(log_path), 5)
    assert printed == got
    out = capsys.readouterr().out.strip().splitlines()
    assert out == got
    assert all(line.startswith("[train]") for line in out)
    assert kaggle_monitor.last_train_lines(str(tmp_path / "missing.log"), 5) == []


def test_kaggle_api_import_error_reports_original_exception(monkeypatch):
    monkeypatch.setitem(sys.modules, "kaggle", None)
    with pytest.raises(kaggle_state.KaggleStateError) as excinfo:
        kaggle_state.get_kaggle_api(apply_secrets=False)
    message = str(excinfo.value)
    assert "ModuleNotFoundError" in message
    assert "kaggle" in message


def test_kaggle_api_loader_resolves_pip_package_with_repo_root_first(tmp_path):
    """A fake installed `kaggle` package must win despite repo root on sys.path."""
    assert not (ROOT / "kaggle" / "__init__.py").exists()
    fake_site = tmp_path / "site-packages"
    package = fake_site / "kaggle"
    (package / "api").mkdir(parents=True)
    (package / "__init__.py").write_text('"""fake kaggle package"""\n', encoding="utf-8")
    (package / "api" / "__init__.py").write_text("", encoding="utf-8")
    (package / "api" / "kaggle_api_extended.py").write_text(
        "class KaggleApi:\n"
        "    def __init__(self):\n"
        "        self.authenticated = False\n"
        "    def authenticate(self):\n"
        "        self.authenticated = True\n",
        encoding="utf-8",
    )
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(fake_site)!r})\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from src import kaggle_state\n"
        "client = kaggle_state.get_kaggle_api(apply_secrets=False)\n"
        "print(json.dumps({\n"
        "    'module': type(client).__module__,\n"
        "    'package_file': sys.modules['kaggle'].__file__,\n"
        "    'authenticated': client.authenticated,\n"
        "}))\n"
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["module"] == "kaggle.api.kaggle_api_extended"
    assert Path(payload["package_file"]).resolve() == (package / "__init__.py").resolve()
    assert payload["authenticated"] is True
    assert not (ROOT / "kaggle").exists()