"""Architecture-only Qwen checkpoint conformance, using real CPU rank groups."""

import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORMATS = ("safetensors", "dcp", "hf")
WORLDS = {"dp1": 1, "dp3": 3, "dp4": 4, "col": 4, "tp": 4, "hsdp": 8}
pytestmark = pytest.mark.skipif(
    not os.environ.get("GDTENSOR_TORCH_TESTS"), reason="set GDTENSOR_TORCH_TESTS=1"
)


def launch(root, jobs, *, full=False):
    failures = []
    for world, tasks in jobs.items():
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
            "--module",
            "tests.gdcp.qwen_shards_worker",
            str(root),
            ";".join(",".join(job) for job in tasks),
        ]
        if full:
            cmd.append("--full")
        rc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=dict(
                os.environ,
                PYTHONPATH=str(ROOT),
                HF_HUB_OFFLINE="1",
                OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1") if full else "1",
            ),
            timeout=10800 if full else 900,
        ).returncode
        if rc:
            failures.append(world)
    return failures


def queue(jobs, key, dest, src, fmt, mode):
    jobs.setdefault(WORLDS[dest], []).append((key, dest, src, fmt, mode))


def test_qwen_architecture_matrix(tmp_path):
    pytest.importorskip("transformers")
    root = Path(os.environ.get("QWEN_SHARD_ROOT", tmp_path))
    root.mkdir(parents=True, exist_ok=True)
    saves, loads = {}, {}
    for key, fmt in itertools.product(("3B", "7B"), FORMATS):
        for src in WORLDS:
            queue_layout(saves, loads, key, fmt, src)
        if key == "7B":
            queue(saves, key, "dp4", "dp4", fmt, "savetied")
            queue(loads, key, "dp3", "dp4", fmt, "loadtied")
    for key in ("3B", "7B"):
        queue(saves, key, "dp1", "dp1", "none", "dense")
    failed_saves = launch(root, saves)
    failed_loads = launch(root, loads)
    assert not (failed_saves or failed_loads), (failed_saves, failed_loads, root)


def test_qwen_official_meta_layouts(tmp_path):
    pytest.importorskip("transformers")
    root = Path(os.environ.get("QWEN_SHARD_ROOT", tmp_path))
    root.mkdir(exist_ok=True, parents=True)
    jobs = {}
    for key, layout in itertools.product(("3B", "7B"), WORLDS):
        queue(jobs, key, layout, layout, "none", "meta")
    assert not launch(root, jobs, full=True)


def test_qwen_rejections_plain_and_fused(tmp_path):
    pytest.importorskip("transformers")
    root = Path(os.environ.get("QWEN_SHARD_ROOT", tmp_path))
    root.mkdir(exist_ok=True, parents=True)
    full = bool(os.environ.get("QWEN_SHARD_FULL_EDGES"))
    jobs = {2: [], 4: []}
    for key, fmt in itertools.product(("3B", "7B"), FORMATS):
        for mode in ("fusedsave", "packedsave", "stridedsave"):
            jobs[2].append((key, "tp2", "tp2", fmt, mode))
        for mode in ("fusedload", "packedload", "stridedload", "plain", "rejected"):
            jobs[4].append(
                (
                    key,
                    "dp4" if not mode.endswith("load") else "tp4",
                    "tp2" if mode.endswith("load") else "dp4",
                    fmt,
                    mode,
                )
            )
    assert not launch(root, jobs, full=full)


FULL_SAVES = (
    ("dp4", "safetensors", ""),
    ("col", "safetensors", ""),
    ("tp", "safetensors", "flat"),
    ("hsdp", "safetensors", ""),
    ("dp4", "dcp", ""),
    ("dp4", "hf", ""),
    ("tp", "dcp", "flat"),
    ("tp", "hf", "flat"),
)


@pytest.mark.skipif(
    not os.environ.get("QWEN_SHARD_FULL_ROOT"),
    reason="requires full-size CPU scratch filesystem",
)
@pytest.mark.parametrize(
    "layout,fmt,kind,model",
    [(*cell, key) for cell in FULL_SAVES for key in ("3B", "7B")]
    + [("dp4", "safetensors", "tied", "7B")],
)
@pytest.mark.large_scratch
def test_qwen_full_checkpoint(model, layout, fmt, kind):
    import shutil
    import tempfile

    root = Path(os.environ["QWEN_SHARD_FULL_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    required = (48 if model == "3B" else 122) * 10**9
    assert shutil.disk_usage(root).free >= 350_000_000_000 + required
    with tempfile.TemporaryDirectory(
        prefix=f"{model}-{layout}-{fmt}-", dir=root
    ) as staging:
        stage = Path(staging)
        run_full_checkpoint(stage, root, layout, model, fmt, kind)


def queue_layout(saves, loads, key, fmt, src):
    for kind in ("", "flat", "stock") if src in ("dp3", "tp") else ("",):
        queue(saves, key, src, src, fmt, "save" + kind)
        targets = (
            {src, "dp3"} if src != "dp3" else ({"dp3", "tp"} if kind else set(WORLDS))
        )
        for dest in sorted(targets):
            queue(loads, key, dest, src, fmt, "load" + kind)


def run_full_checkpoint(stage, root, layout, model, fmt, kind):
    try:
        for target, action in ((layout, "save"), ("dp3", "load")):
            job = (model, target, layout, fmt, action + kind)
            assert not launch(stage, {WORLDS[target]: [job]}, full=True)
    finally:
        if (stage / "results.jsonl").exists():
            (stage / "results.jsonl").replace(root / (stage.name + ".jsonl"))
