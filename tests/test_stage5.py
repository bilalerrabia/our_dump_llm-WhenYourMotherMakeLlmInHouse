"""Stage 5 tests: sweep flag pass-through/order and cleanup_run."""

import json
from pathlib import Path

import pytest

from colab.sweep import (
    apply_run_order,
    build_run_plan,
    build_train_command,
    parse_args as sweep_parse_args,
    run_name,
    sweep,
    validate_sweep_presets,
)
from scripts.cleanup_run import (
    CleanupRefused,
    cleanup_run,
    main as cleanup_main,
    parse_args as cleanup_parse_args,
)


def _flags(cmd: list[str]) -> dict:
    flags = {}
    i = 0
    while i < len(cmd):
        token = cmd[i]
        if token.startswith("--"):
            if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                flags[token] = cmd[i + 1]
                i += 2
            else:
                flags[token] = True
                i += 1
        else:
            i += 1
    return flags


def test_sweep_cli_defaults_and_train_flag_pass_through(tmp_path):
    args = sweep_parse_args([])
    assert args.lr == pytest.approx(3e-4)
    assert args.lr_min_frac == pytest.approx(0.1)
    assert args.warmup_steps is None
    assert args.sync_keep_last == 2
    assert args.sync_max_gb == pytest.approx(3.7)
    assert args.sweep_presets is None
    assert args.run_order is None

    payload = sweep(
        sweep_parse_args(
            [
                "--runs", "moe:gqa2_mla224:gqa:123",
                "--work-dir", str(tmp_path / "work"),
                "--drive-root", str(tmp_path / "drive"),
                "--data-manifest", str(tmp_path / "manifest.json"),
                "--expert-inner-dim", "32",
                "--lr", "0.001",
                "--lr-min-frac", "0.25",
                "--warmup-steps", "7",
                "--sync-keep-last", "4",
                "--sync-max-gb", "1.5",
                "--dry-run",
            ]
        )
    )
    cmd = payload["runs"][0]["command"]
    flags = _flags(cmd)
    assert flags["--lr"] == "0.001"
    assert flags["--lr-min-frac"] == "0.25"
    assert flags["--warmup-steps"] == "7"
    assert flags["--sync-keep-last"] == "4"
    assert flags["--sync-max-gb"] == "1.5"

    # Default (warmup None) omits --warmup-steps so train derives it.
    payload_default = sweep(
        sweep_parse_args(
            [
                "--runs", "moe:gqa2_mla224:gqa:123",
                "--work-dir", str(tmp_path / "work2"),
                "--drive-root", str(tmp_path / "drive2"),
                "--data-manifest", str(tmp_path / "manifest.json"),
                "--expert-inner-dim", "32",
                "--dry-run",
            ]
        )
    )
    flags_default = _flags(payload_default["runs"][0]["command"])
    assert "--warmup-steps" not in flags_default
    assert flags_default["--lr"] == "0.0003"
    assert flags_default["--lr-min-frac"] == "0.1"
    assert flags_default["--sync-keep-last"] == "2"
    assert flags_default["--sync-max-gb"] == "3.7"

    # build_train_command reads the config entries directly.
    entry = build_run_plan(
        runs=["moe:mha_ref:mha:123"], total_tokens=64
    )[0]
    cfg = {
        "data_manifest": "m.json",
        "matching": None,
        "vocab_size": 64,
        "target_params": 133_700_000,
        "expert_inner_dim": 16,
        "tiny_experts": None,
        "context_length": 8,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 1,
        "micro_batch": 2,
        "grad_accum": 1,
        "global_batch_tokens": 0,
        "lr": 0.0007,
        "lr_min_frac": 0.3,
        "warmup_steps": 11,
        "weight_decay": 0.1,
        "eval_every": 2,
        "eval_batches": 1,
        "log_every": 1,
        "precision": "fp32",
        "device": "cpu",
        "save_every_min": 0.0,
        "sync_keep_last": 3,
        "sync_max_gb": 2.0,
        "kv_lora_rank_override": None,
        "qk_rope_head_dim_override": None,
    }
    flags2 = _flags(build_train_command(entry, cfg, run_dir="r", sync_dir="s", total_tokens=64))
    assert flags2["--lr"] == "0.0007"
    assert flags2["--lr-min-frac"] == "0.3"
    assert flags2["--warmup-steps"] == "11"
    assert flags2["--sync-keep-last"] == "3"
    assert flags2["--sync-max-gb"] == "2.0"


def test_sweep_presets_subset_and_sweep_seeds(tmp_path):
    assert validate_sweep_presets(None) == list(
        ("gqa1_mla96", "gqa3_mla352", "gqa6_mla736")
    )
    assert validate_sweep_presets(["gqa1_mla96,gqa3_mla352"]) == [
        "gqa1_mla96", "gqa3_mla352"
    ]
    assert validate_sweep_presets(["gqa6_mla736", "gqa6_mla736"]) == ["gqa6_mla736"]
    with pytest.raises(ValueError, match="unknown sweep preset"):
        validate_sweep_presets(["gqa2_mla224"])

    args = sweep_parse_args(
        [
            "--include-sweep",
            "--seeds", "123",
            "--sweep-seeds", "456", "789",
            "--sweep-presets", "gqa1_mla96,gqa3_mla352",
        ]
    )
    plan = build_run_plan(
        runs=None,
        seeds=args.seeds,
        sweep_seeds=args.sweep_seeds,
        sweep_presets=args.sweep_presets,
        include_sweep=True,
    )
    assert len(plan) == 3 + 2 * 2 * 2
    sweep_entries = plan[3:]
    assert {e["preset"] for e in sweep_entries} == {"gqa1_mla96", "gqa3_mla352"}
    assert {e["variant"] for e in sweep_entries} == {"gqa", "mla"}
    assert {e["seed"] for e in sweep_entries} == {456, 789}
    assert all(e["total_tokens"] == 200_000_000 for e in sweep_entries)
    assert all(e["total_tokens"] == 2_600_000_000 for e in plan[:3])

    payload = sweep(
        sweep_parse_args(
            [
                "--include-sweep",
                "--seeds", "123",
                "--sweep-seeds", "9",
                "--sweep-presets", "gqa6_mla736",
                "--work-dir", str(tmp_path / "work"),
                "--drive-root", str(tmp_path / "drive"),
                "--data-manifest", str(tmp_path / "none.json"),
                "--expert-inner-dim", "16",
                "--dry-run",
            ]
        )
    )
    sweep_runs = [r for r in payload["runs"] if r["status"] == "dry_run" and "gqa6_mla736" in r["run"]]
    assert {r["run"] for r in sweep_runs} == {
        "moe_gqa_gqa6_mla736_s9",
        "moe_mla_gqa6_mla736_s9",
    }
    assert payload["sweep_presets"] == ["gqa6_mla736"]
    assert payload["sweep_seeds"] == [9]


def test_run_order_variants_explicit_names_and_dry_run(tmp_path):
    plan = build_run_plan(runs=None, seeds=(123, 456), include_sweep=False)
    ordered = apply_run_order(plan, "gqa,mha,mla")
    assert [run_name(e) for e in ordered] == [
        "moe_gqa_gqa2_mla224_s123",
        "moe_gqa_gqa2_mla224_s456",
        "moe_mha_mha_ref_s123",
        "moe_mha_mha_ref_s456",
        "moe_mla_gqa2_mla224_s123",
        "moe_mla_gqa2_mla224_s456",
    ]
    explicit = [run_name(e) for e in plan][::-1]
    assert [run_name(e) for e in apply_run_order(plan, ",".join(explicit))] == explicit
    with pytest.raises(ValueError, match="missing"):
        apply_run_order(plan, "gqa,mla")
    with pytest.raises(ValueError, match="duplicate"):
        apply_run_order(plan, "gqa,gqa")
    with pytest.raises(ValueError, match="must all be"):
        apply_run_order(plan, "moe_gqa_gqa2_mla224_s123,mha")
    with pytest.raises(ValueError, match="missing runs"):
        apply_run_order(plan, "moe_gqa_gqa2_mla224_s123")

    payload = sweep(
        sweep_parse_args(
            [
                "--seeds", "123", "456",
                "--run-order", "mla,gqa,mha",
                "--work-dir", str(tmp_path / "work"),
                "--drive-root", str(tmp_path / "drive"),
                "--data-manifest", str(tmp_path / "m.json"),
                "--expert-inner-dim", "16",
                "--dry-run",
            ]
        )
    )
    names = [row["run"] for row in payload["runs"]]
    assert names[:2] == [
        "moe_mla_gqa2_mla224_s123", "moe_mla_gqa2_mla224_s456",
    ]
    assert names[2:4] == [
        "moe_gqa_gqa2_mla224_s123", "moe_gqa_gqa2_mla224_s456",
    ]
    assert names[4:] == [
        "moe_mha_mha_ref_s123", "moe_mha_mha_ref_s456",
    ]
    assert payload["run_order"] == ["mla", "gqa", "mha"]


def test_sweep_prints_drive_bytes_at_end(tmp_path, capsys):
    work = tmp_path / "work"
    drive = tmp_path / "drive"
    name = "moe_gqa_gqa2_mla224_s123"
    sync_dir = drive / "runs" / name
    (sync_dir / "checkpoints").mkdir(parents=True)
    (sync_dir / "summary.json").write_text(json.dumps({"status": "complete"}))
    (sync_dir / "metrics.jsonl").write_bytes(b"x" * 300)
    (sync_dir / "checkpoints" / "best.pt").write_bytes(b"b" * 500)
    expected = 500 + (sync_dir / "summary.json").stat().st_size + 300

    payload = sweep(
        sweep_parse_args(
            [
                "--runs", "moe:gqa2_mla224:gqa:123",
                "--work-dir", str(work),
                "--drive-root", str(drive),
                "--data-manifest", str(tmp_path / "m.json"),
                "--expert-inner-dim", "32",
                "--dry-run",
            ]
        )
    )
    out = capsys.readouterr().out
    assert payload["runs"][0]["status"] == "skipped_complete"
    assert payload["runs"][0]["drive_bytes"] == expected
    assert payload["drive_bytes"]["runs"][name] == expected
    assert payload["drive_bytes"]["total_bytes"] == expected
    assert f"[drive] {name}: {expected:,} bytes" in out
    assert "[drive] total:" in out
    # Summaries persisted on disk include the drive bytes.
    saved = json.loads((work / "sweep_summary.json").read_text())
    assert saved["drive_bytes"]["total_bytes"] == expected


def _make_run(root: Path, *, status="complete", size1=100, size2=200):
    ckpt = root / "checkpoints"
    ckpt.mkdir(parents=True)
    (root / "summary.json").write_text(json.dumps({"status": status}))
    (root / "metrics.jsonl").write_bytes(b"m" * 20)
    (ckpt / "step_1.pt").write_bytes(b"a" * size1)
    (ckpt / "step_2.pt").write_bytes(b"b" * size2)
    (ckpt / "best.pt").write_bytes(b"c" * 50)
    (ckpt / "latest.json").write_text(json.dumps({"path": "step_2.pt", "step": 2}))
    (root / "sync_state.json").write_text(json.dumps({"step": 2}))
    return root


def test_cleanup_dry_run_and_delete_only_step_checkpoints(tmp_path, capsys):
    run_dir = _make_run(tmp_path / "drive_run", status="complete")
    total = 100 + 200
    dry = cleanup_run(str(run_dir), dry_run=True)
    out = capsys.readouterr().out
    assert dry["dry_run"] is True
    assert dry["deleted"] == []
    assert dry["freed_bytes"] == 0
    assert dry["would_free_bytes"] == total
    assert set(dry["would_delete"]) == {
        "checkpoints/step_1.pt", "checkpoints/step_2.pt"
    }
    assert "would delete" in out and f"{total}" in out
    assert (run_dir / "checkpoints" / "step_1.pt").exists()
    assert (run_dir / "checkpoints" / "step_2.pt").exists()

    result = cleanup_run(str(run_dir), dry_run=False)
    out = capsys.readouterr().out
    assert result["dry_run"] is False
    assert set(result["deleted"]) == {
        "checkpoints/step_1.pt", "checkpoints/step_2.pt"
    }
    assert result["freed_bytes"] == total
    assert "freed 300 bytes" in out
    assert not (run_dir / "checkpoints" / "step_1.pt").exists()
    assert not (run_dir / "checkpoints" / "step_2.pt").exists()
    for kept in (
        run_dir / "checkpoints" / "best.pt",
        run_dir / "summary.json",
        run_dir / "metrics.jsonl",
        run_dir / "checkpoints" / "latest.json",
    ):
        assert kept.exists(), kept
    assert result["kept"]


def test_cleanup_handles_root_level_step_files(tmp_path):
    run_dir = _make_run(tmp_path / "run", status="complete", size1=10, size2=0)
    root_step = run_dir / "step_3.pt"
    root_step.write_bytes(b"z" * 30)
    result = cleanup_run(str(run_dir))
    assert "step_3.pt" in result["deleted"]
    assert not root_step.exists()
    assert result["freed_bytes"] == 10 + 0 + 30


@pytest.mark.parametrize("status", ["running", None, "failed"])
def test_cleanup_refuses_non_complete_run(tmp_path, capsys, status):
    run_dir = _make_run(tmp_path / "run", status=status)
    with pytest.raises(CleanupRefused):
        cleanup_run(str(run_dir), dry_run=False)
    with pytest.raises(CleanupRefused):
        cleanup_run(str(run_dir), dry_run=True)
    assert (run_dir / "checkpoints" / "step_1.pt").exists()
    assert (run_dir / "checkpoints" / "step_2.pt").exists()
    with pytest.raises(SystemExit) as exc:
        cleanup_main(["--drive-run-dir", str(run_dir), "--dry-run"])
    assert exc.value.code == 1
    assert "refusing" in capsys.readouterr().err
    assert (run_dir / "checkpoints" / "step_1.pt").exists()


def test_cleanup_refuses_missing_summary_and_supports_cli(tmp_path, capsys):
    run_dir = tmp_path / "no_summary"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "step_1.pt").write_bytes(b"a" * 10)
    with pytest.raises(CleanupRefused, match="missing summary"):
        cleanup_run(str(run_dir))
    assert (run_dir / "checkpoints" / "step_1.pt").exists()

    complete = _make_run(tmp_path / "cli_run", status="complete")
    args = cleanup_parse_args(["--drive-run-dir", str(complete), "--dry-run"])
    assert args.drive_run_dir == str(complete) and args.dry_run is True
    payload = cleanup_main(["--drive-run-dir", str(complete)])
    capsys.readouterr()
    assert payload["status"] == "complete" and payload["freed_bytes"] == 300
    assert (complete / "checkpoints" / "best.pt").exists()