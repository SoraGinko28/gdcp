"""Tests for 3D-scalable GDCP storage evaluation suite (Model x Cluster x Parallelism)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.storage_eval.backend import (
    FORMATS,
    parse_mesh_arg,
    resolve_parallel_spec,
)
from benchmarks.storage_eval.cluster.controller import step_hash
from benchmarks.storage_eval.kimi_k2 import build_model as build_kimi_model
from benchmarks.storage_eval.kimi_k2 import parameter_specs as kimi_parameter_specs
from benchmarks.storage_eval.models import (
    ModelSpec,
    estimate_checkpoint,
    estimate_vm_admission,
)
from benchmarks.storage_eval.storage_hooks import (
    NoOpStorageHook,
    StorageMetricsHook,
    load_storage_hook,
)
from benchmarks.storage_eval.suite import (
    BUILT_IN_SUITES,
    EvalCase,
    ReshardTarget,
    build_plan,
    build_suite,
    case_config_hash,
    load_suite_file,
    run_suite,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]


class _DummyStorageHook(StorageMetricsHook):
    name = "dummy-test-hook"

    def finalize(self, context, report):
        return {"hook": self.name, "status": "ok", "custom": self.config.get("tag")}


def test_all_model_presets_estimate_offline_and_scale_monotonically():
    dense_sizes = {}
    for name in ("tiny", "1b", "3b", "7b", "8b", "14b", "32b", "70b", "110b"):
        est = estimate_checkpoint(ModelSpec(config=name), state="adamw-master")
        assert est["parameter_count"] > 0
        assert est["total_logical_bytes"] == est["parameter_count"] * 14
        dense_sizes[name] = est["parameter_count"]
    assert (
        dense_sizes["tiny"] < dense_sizes["1b"] < dense_sizes["3b"] < dense_sizes["7b"]
    )
    assert (
        dense_sizes["8b"]
        < dense_sizes["14b"]
        < dense_sizes["32b"]
        < dense_sizes["70b"]
        < dense_sizes["110b"]
    )

    for moe in ("kimi-k2-tiny", "kimi-k2-2l", "kimi-k2-4l", "kimi-k2"):
        est = estimate_checkpoint(ModelSpec(config=moe), state="adamw-master")
        assert est["model_type"] == "kimi_k2"
        assert est["total_logical_bytes"] == est["parameter_count"] * 14
    full_moe = estimate_checkpoint(ModelSpec(config="kimi-k2"), state="adamw")
    assert any("High tensor count" in w for w in full_moe["warnings"])


def test_parametric_model_overrides_and_kimi_linear_modules():
    base = estimate_checkpoint(
        ModelSpec(config="7b", num_layers=2, tie_word_embeddings=False)
    )
    tied = estimate_checkpoint(
        ModelSpec(config="7b", num_layers=2, tie_word_embeddings=True)
    )
    assert tied["parameter_count"] < base["parameter_count"]

    moe_small = estimate_checkpoint(ModelSpec(config="kimi-k2-2l", num_experts=8))
    moe_full = estimate_checkpoint(ModelSpec(config="kimi-k2-2l"))
    assert moe_small["parameter_count"] < moe_full["parameter_count"]

    cfg = json.loads(
        (PACKAGE_ROOT / "configs" / "kimi-k2-tiny" / "config.json").read_text()
    )
    expected_specs = [(n, s) for n, s, _ in kimi_parameter_specs(cfg)]
    with torch.device("meta"):
        model = build_kimi_model(cfg, torch.bfloat16)
    actual_specs = [(n, tuple(p.shape)) for n, p in model.named_parameters()]
    assert actual_specs == expected_specs
    assert any(isinstance(m, torch.nn.Linear) for m in model.modules())


def test_parameterized_mesh_resolution_and_validation():
    assert parse_mesh_arg("2x4x2") == (2, 4, 2)
    assert parse_mesh_arg("dp_replicate=2,dp_shard=8,tp=4") == (2, 8, 4)
    assert parse_mesh_arg("4x2") == (1, 4, 2)

    p1 = resolve_parallel_spec("hsdp", 16, dp_replicate=4)
    assert (p1.dp_replicate, p1.dp_shard, p1.tp) == (4, 4, 1)
    assert p1.mesh_shape == (4, 4)

    p2 = resolve_parallel_spec("hsdp-tp-mixed", 64, mesh="2x16x2")
    assert (p2.dp_replicate, p2.dp_shard, p2.tp) == (2, 16, 2)
    assert p2.tp_style == "mixed"
    assert p2.mesh_dim_names == ("replica", "dp", "tp")

    p3 = resolve_parallel_spec("placement", 8, placement_policy="mixed-o-proj")
    assert p3.placement_policy == "mixed-o-proj"

    with pytest.raises(ValueError, match="does not match world_size"):
        resolve_parallel_spec("hsdp-tp", 8, dp_replicate=2, dp_shard=2, tp=4)


def test_storage_hook_default_todo_and_custom_loader(tmp_path):
    default_hook = load_storage_hook("todo")
    assert isinstance(default_hook, NoOpStorageHook)
    assert default_hook.finalize(None, {})["status"] == "todo"

    cfg_path = tmp_path / "hook.json"
    cfg_path.write_text(json.dumps({"tag": "efs-v4.1"}))
    loaded = load_storage_hook(f"{__name__}:_DummyStorageHook", cfg_path)
    assert loaded.finalize(None, {}) == {
        "hook": "dummy-test-hook",
        "status": "ok",
        "custom": "efs-v4.1",
    }


def test_all_builtin_and_example_suites_build_and_plan():
    for name in BUILT_IN_SUITES:
        cases = build_suite(name, ranks=8)
        assert cases, f"Suite {name} should not be empty"
        assert {c.checkpoint_format for c in cases} == set(FORMATS)
    custom = load_suite_file(
        PACKAGE_ROOT / "configs" / "suites" / "example_custom_suite.json"
    )
    assert len(custom) == 3
    plan = build_plan(custom)
    assert plan["case_count"] == 3
    assert plan["preflight"]["peak_case_estimated_bytes"] > 0


@pytest.mark.parametrize("fmt", FORMATS)
def test_end_to_end_reshard_and_moe_dp_tp_across_all_formats(tmp_path, fmt):
    """Verify cross-layout, uneven world-size reshard, and MoE DPxTP with byte checks."""
    cases = [
        EvalCase(
            case_id=f"e2e_moe_dptp_{fmt}",
            category="smoke",
            model="kimi-k2-tiny",
            ranks=4,
            layout="dp-tp-mixed",
            dp_shard=2,
            tp=2,
            checkpoint_format=fmt,
            state="adamw-master",
            sink="check",
            pattern="prng",
        ),
        EvalCase(
            case_id=f"e2e_reshard_{fmt}",
            category="reshard",
            model="tiny",
            ranks=4,
            layout="fsdp",
            checkpoint_format=fmt,
            state="adamw-master",
            sink="check",
            pattern="prng",
            reshard_targets=[
                ReshardTarget(name="fsdp-w3-uneven", ranks=3, layout="fsdp"),
                ReshardTarget(
                    name="hsdp-tp-2x1x2",
                    ranks=4,
                    layout="hsdp-tp-mixed",
                    dp_replicate=2,
                    dp_shard=1,
                    tp=2,
                ),
            ],
        ),
    ]
    out_dir = tmp_path / f"out-{fmt}"
    ckpt_dir = tmp_path / f"ckpt-{fmt}"
    summary = run_suite(
        cases,
        output_dir=out_dir,
        checkpoint_root=ckpt_dir,
        verify=True,
        ring_bytes=1024,
        block_bytes=1024,
    )
    assert summary["passed"] == 2 and summary["failed"] == 0
    assert summary["storage_metrics"]["status"] == "todo"
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "results.json").is_file()
    assert (out_dir / "report.md").is_file()
    rows = list(csv.DictReader((out_dir / "results.csv").open()))
    assert any(r["step"] == "reshard:fsdp-w3-uneven" for r in rows)
    assert any(r["step"] == "reshard:hsdp-tp-2x1x2" for r in rows)
    assert all(r["storage_metrics_status"] == "todo" for r in rows)
    assert all(int(r["moved_bytes"]) > 0 and r["framework"] == "fsdp2" for r in rows)
    assert all(rec["delete_seconds"] > 0 for rec in summary["results"])
    scalars = out_dir / "cases" / cases[1].case_id / "save" / "expected_scalars.json"
    assert json.loads(scalars.read_text())["scalars"]["optimizer"]
    assert not any(ckpt_dir.iterdir()), "checkpoints should be cleaned up by default"


def test_torchrun_env_launcher_end_to_end(tmp_path):
    """Verify --launcher env works cleanly under torch.distributed.run."""
    out_dir = tmp_path / "torchrun-out"
    ckpt_dir = tmp_path / "torchrun-ckpt"
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PET_LOCAL_ADDR"] = "127.0.0.1"
    env["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        "4",
        "-m",
        "benchmarks.storage_eval.run",
        "--implementation",
        "gdcp",
        "--launcher",
        "env",
        "--config",
        "tiny",
        "--output",
        str(out_dir),
        "--checkpoint-root",
        str(ckpt_dir),
        "--layout",
        "dp-tp-mixed",
        "--mesh",
        "2x2",
        "--checkpoint-format",
        "dcp",
        "--state",
        "adamw-master",
        "--sink",
        "check",
        "--ring-bytes",
        "1024",
        "--block-bytes",
        "1024",
    ]
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((out_dir / "report.json").read_text())
    assert report["cluster"]["world_size"] == 4
    assert report["parallel"]["tp"] == 2 and report["parallel"]["dp_shard"] == 2
    assert report["storage_metrics"]["summary"]["status"] == "todo"
    assert not ckpt_dir.exists()


@pytest.mark.parametrize(
    "filename",
    [
        "01_L0_smoke.json",
        "02_L1_functional.json",
        "03_L2_benchmark.json",
        "04_L3_extreme.json",
        "05_reshard.json",
    ],
)
def test_layered_suites_are_declarative(filename):
    cases = load_suite_file(PACKAGE_ROOT / "configs" / "suites" / filename)
    assert {case.checkpoint_format for case in cases} == set(FORMATS)
    assert all(case.pattern == "prng" for case in cases)
    assert len({case_config_hash(case) for case in cases}) == len(cases)


def test_full_dedup_entry_limit_and_budget():
    cases = build_suite("full", ranks=8)
    assert len({case_config_hash(case) for case in cases}) == len(cases)
    hf = estimate_checkpoint(
        ModelSpec("110b"), state="adamw-master", checkpoint_format="hf", world_size=64
    )
    shards = estimate_checkpoint(ModelSpec("110b"), state="adamw-master", world_size=64)
    assert hf["max_entry_bytes"] == 152064 * 8192 * 4
    assert shards["max_entry_bytes"] < hf["max_entry_bytes"]
    assert any("W=64" in warning for warning in hf["warnings"])
    assert not estimate_vm_admission(hf, world_size=7, ranks_per_vm=2)["admitted"]
    assert not build_plan(cases[:1], efs_budget_gib=1e-6)["preflight"]["efs_budget_ok"]


def test_emit_steps_cli_with_no_efs_or_ssh(tmp_path):
    path = tmp_path / "steps.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "benchmarks/storage_eval/run_eval.py",
            "--suite-file",
            "benchmarks/storage_eval/configs/suites/01_L0_smoke.json",
            "--case-filter",
            "l0-tiny-hf",
            "--run-id",
            "offline-test",
            "--efs-budget-gib",
            "1",
            "--emit-steps",
            str(path),
            "--print-commands",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    steps = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(steps) == 2
    assert steps[0]["keep"] and not steps[-1]["keep"]
    assert steps[1]["source_topology"]["world_size"] == 2
    assert steps[1]["topology"]["world_size"] == 1
    assert all(step["step_hash"] == step_hash(step) for step in steps)
    assert "--master-port" in proc.stdout and '"$MASTER_PORT"' in proc.stdout


def test_hf_shard_size_repeated_save_and_stage_metrics(tmp_path):
    output = tmp_path / "output"
    checkpoint = tmp_path / "checkpoint"
    output.mkdir()
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.storage_eval.run",
        "--implementation",
        "gdcp",
        "--config",
        "tiny",
        "--ranks",
        "1",
        "--state",
        "adamw-master",
        "--checkpoint-format",
        "hf",
        "--max-shard-size",
        "20000",
        "--output",
        str(output),
        "--checkpoint-root",
        str(checkpoint),
        "--pattern",
        "prng",
        "--sink",
        "check",
        "--stage-profile",
        "--phases",
        "save,load",
        "--repeats",
        "2",
        "--keep",
    ]
    subprocess.run(
        cmd, cwd=REPO_ROOT, check=True, capture_output=True, text=True, timeout=180
    )
    report = json.loads((output / "report.json").read_text())
    assert set(report["phases"]) == {"save", "load", "save#r2", "load#r2"}
    for repeat in (1, 2):
        assert len(list((checkpoint / f"r{repeat}").glob("*.safetensors"))) > 1
        assert (checkpoint / f"r{repeat}" / "expected_scalars.json").is_file()
    for phase in report["phases"].values():
        assert sum(phase["stage_buckets"].values()) == pytest.approx(phase["seconds"])
        assert phase["window"]["end_ns"] >= phase["window"]["start_ns"]
        assert phase["end_to_end_gib_s"] == phase["throughput_gib_s"] > 0
        assert phase["storage_payload_gib_s"] > 0
    assert report["clock_anchors"][0]["realtime_ns"] > 0


def test_profiler_observes_optional_torch_runtime_symbols():
    from importlib.util import find_spec

    from benchmarks.storage_eval.frameworks import get_driver
    from benchmarks.storage_eval.profile import StageProfiler

    specs = get_driver("fsdp2").profiler_patch_specs()
    runtime = "gdcp.adapters._torch_runtime"
    target = runtime if find_spec(runtime) else "gdcp.adapters.fsdp2"
    assert any(
        module == target and label == "mapping" for module, _, label, _, _ in specs
    )
    with pytest.warns(RuntimeWarning, match="step_0_missing_symbol"):
        with StageProfiler(
            0,
            patch_specs=(
                *specs,
                (runtime, "step_0_missing_symbol", "mapping", None, True),
            ),
        ) as profile:
            assert any(
                "step_0_missing_symbol" in warning for warning in profile.warnings
            )
