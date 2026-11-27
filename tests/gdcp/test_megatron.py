"""Megatron facade validation, TP/DP geometry and Gloo checkpoint coverage."""

import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest

from gdcp import MegatronCheckpointer


ROOT = Path(__file__).resolve().parents[2]


def test_neutral_import_and_option_validation(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import gdcp, gdcp.checkpointer, gdcp.state, gdcp.policy, gdcp.desc, "
            "gdcp.backend, gdcp.core, gdcp.hf, sys; "
            "assert not {'torch', 'megatron'} & sys.modules.keys()",
        ],
        cwd=ROOT,
        check=True,
    )
    with pytest.raises(NotImplementedError, match="hf_dtype"):
        MegatronCheckpointer.save(tmp_path, {}, hf_dtype=None)
    with pytest.raises(NotImplementedError, match="async_fast_checkpoint"):
        MegatronCheckpointer.save(tmp_path, {}, async_fast_checkpoint=True)
    with pytest.raises(NotImplementedError, match="cp_size"):
        MegatronCheckpointer.load(tmp_path, {}, cp_size=2)
    with pytest.raises(ValueError, match="max_shard_size"):
        MegatronCheckpointer.save(tmp_path, {}, max_shard_size=123)


@pytest.mark.parametrize("layout", ["replicate", "row", "column", "strided"])
def test_megatron_canonical_intervals(layout):
    pytest.importorskip("torch")
    from gdcp.adapters._megatron_optimizer import canonical_interval
    from gdcp.adapters._torch_runtime import _local_mesh
    from gdtensor.builder import (
        GlobalTensorMeta,
        NaiveDTensor,
        NamedDTensor,
        Replicate,
        Shard,
        StridedShard,
    )
    from gdtensor_conn._geometry import owned_intervals

    local = (2, 3) if layout == "strided" else (5, 3)
    tp, dp = 2, 4
    shape = list(local)
    if layout != "replicate":
        shape[1 if layout == "row" else 0] *= tp
    placement = {
        "replicate": Replicate(),
        "row": Shard(1),
        "column": Shard(0),
        "strided": StridedShard(0, 2),
    }[layout]
    mesh = _local_mesh(tuple(range(tp * dp)), (tp, dp), tp * dp)
    model = NamedDTensor(
        "model",
        NaiveDTensor(GlobalTensorMeta(shape, "F32", 4), [placement, Replicate()], mesh),
    )
    optimizer = NamedDTensor(
        "optimizer",
        NaiveDTensor(GlobalTensorMeta(shape, "F32", 4), [placement, Shard(0)], mesh),
    )

    def elements(tensor, rank):
        return [
            index
            for start, end in owned_intervals(tensor, "compute", rank)
            for index in range(start, end)
        ]

    for t in range(tp):
        packed = elements(model, t * dp)
        for d in range(dp):
            start, end = canonical_interval(local, dp, d)
            assert elements(optimizer, t * dp + d) == packed[start:end]


def test_megatron_single_rank_rejections(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "rejected"
    with pytest.raises(NotImplementedError, match="DistributedOptimizer"):
        MegatronCheckpointer.save(
            path, {"model": model, "optimizer": torch.optim.AdamW(model.parameters())}
        )
    with pytest.raises(NotImplementedError, match="data_accessor"):
        MegatronCheckpointer.save(
            path,
            {"model": model, "optimizer": object()},
            data_accessor=lambda request: request,
        )
    for axis in ("pp", "ep", "cp", "gtp_remat", "expt_gtp_remat"):
        setattr(model, f"{axis}_size", 2)
        with pytest.raises(NotImplementedError, match=axis.upper()):
            MegatronCheckpointer.save(path, {"model": model})
        delattr(model, f"{axis}_size")


@pytest.mark.parametrize(
    "filename",
    [
        ".metadata",
        "model/.metadata",
        "optimizer/.metadata",
        "model.safetensors",
        "model.safetensors.index.json",
    ],
)
def test_megatron_rejects_markerless_native_formats(tmp_path, filename):
    torch = pytest.importorskip("torch")
    file = tmp_path / filename
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"unreadable payload")
    with pytest.raises(ValueError, match="native HF/DCP formats are not supported"):
        MegatronCheckpointer.load(tmp_path, {"model": torch.nn.Linear(2, 2)})


def test_megatron_rejects_fused_adam_and_nested_chain(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp.adapters._megatron_optimizer import _OPTIMIZER_ATTRS

    class FusedAdam(torch.optim.AdamW):
        pass

    class ChainedOptimizer:
        chained_optimizers = ()

        @property
        def optimizer(self):
            raise AssertionError("nested optimizer property accessed")

    model = torch.nn.Linear(2, 2)
    distributed = SimpleNamespace(**dict.fromkeys(_OPTIMIZER_ATTRS))
    distributed.optimizer = FusedAdam(model.parameters())
    with pytest.raises(NotImplementedError, match="TE/Apex FusedAdam is not supported"):
        MegatronCheckpointer.save(tmp_path, {"model": model, "optimizer": distributed})
    chained = SimpleNamespace(chained_optimizers=[ChainedOptimizer()])
    with pytest.raises(NotImplementedError, match="nested Megatron ChainedOptimizer"):
        MegatronCheckpointer.save(tmp_path, {"model": model, "optimizer": chained})


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
def test_megatron_rejects_non_finite_optimizer_state(value):
    torch = pytest.importorskip("torch")
    from gdcp.adapters._megatron_optimizer import _portable

    with pytest.raises(
        ValueError, match="non-finite float in Megatron optimizer state"
    ):
        _portable({"scale": torch.tensor([value])})


def test_megatron_unwraps_only_supported_wrappers(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp.adapters.megatron import _unwrap_model
    from gdcp.desc import read_manifest

    class Float16Module(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    class DistributedDataParallel(Float16Module):
        pass

    class FullyShardedDataParallel(Float16Module):
        pass

    model = torch.nn.Module()
    model.register_parameter("bias", torch.nn.Parameter(torch.ones(2)))
    model.add_module("module", torch.nn.Linear(2, 2, bias=False))
    wrapper = DistributedDataParallel(Float16Module(model))
    assert _unwrap_model([wrapper]) == (wrapper, model)
    assert _unwrap_model(model) == (model, model)
    MegatronCheckpointer.save(tmp_path, {"model": wrapper})
    saved = read_manifest(tmp_path).components["model"]["tensors"]
    assert {item["id"] for item in saved} == {"bias", "module.weight"}
    with pytest.raises(NotImplementedError, match="Megatron FSDP"):
        _unwrap_model(DistributedDataParallel(FullyShardedDataParallel(model)))


def test_megatron_rejects_transformer_engine_extra_state(tmp_path):
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Linear):
        def get_extra_state(self):
            return torch.zeros(1, dtype=torch.uint8)

    model = torch.nn.Module()
    model.add_module("layer", Model(2, 2))
    with pytest.raises(
        NotImplementedError, match=r"layer\._extra_state: TransformerEngine"
    ):
        MegatronCheckpointer.save(tmp_path, {"model": model})


@pytest.mark.parametrize(
    "options", [{"num_moe_experts": 2}, {"expert_tensor_parallel_size": 2}]
)
def test_megatron_rejects_moe(tmp_path, options):
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(2, 2)
    setattr(layer, "config", SimpleNamespace(**options))
    with pytest.raises(NotImplementedError, match="MoE / expert parallelism"):
        MegatronCheckpointer.save(tmp_path, {"model": torch.nn.Sequential(layer)})


@pytest.mark.parametrize("allow_native_formats", [False, True])
def test_hdfs_stage_markerless_metadata(tmp_path, allow_native_formats):
    from gdcp import _hdfs

    files = {tmp_path / "model.safetensors": 8, tmp_path / "model/.metadata": 16}
    fetched = []
    cache = SimpleNamespace(root=tmp_path, sizes=files, fetch=fetched.append)
    with ExitStack() as stack:
        _hdfs._stage_metadata(
            cache,
            selective=True,
            stack=stack,
            allow_native_formats=allow_native_formats,
        )
        if not allow_native_formats:
            assert _hdfs.cache_for(tmp_path) is cache
            assert all(_hdfs.is_file(path) for path in files)
    assert fetched == (list(files) if allow_native_formats else [])


def test_megatron_global_steps(tmp_path):
    pytest.importorskip("torch")
    from gdcp.desc import read_manifest

    for step in (5, 21):
        MegatronCheckpointer.save(tmp_path, {"extra_state": step}, global_steps=step)
        assert read_manifest(tmp_path / f"global_step_{step}").global_steps == step
    state = {"extra_state": None}
    MegatronCheckpointer.load(tmp_path, state)
    assert state["extra_state"] == 21
    MegatronCheckpointer.save(
        tmp_path,
        {"extra_state": 42},
        global_steps=42,
        ignore_append_global_steps_to_folder=True,
    )
    assert read_manifest(tmp_path).global_steps == 42
    assert not (tmp_path / "global_step_42").exists()
    MegatronCheckpointer.load(tmp_path, state)
    assert state["extra_state"] == 42


def test_megatron_custom_model_accessor_and_common_state(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp.adapters.torch_access import TorchAccessor

    class TinyModel(torch.nn.Linear):
        def get_extra_state(self):
            return None

    def accessor(request):
        assert request.component == "model"
        return TorchAccessor(request.tensors, {})

    source, target = TinyModel(2, 2), TinyModel(2, 2)
    MegatronCheckpointer.save(
        tmp_path,
        {"model": source, "extra_state": {"iteration": 3}},
        data_accessor=accessor,
    )
    state = {"model": target}
    MegatronCheckpointer.load(tmp_path, state, data_accessor=accessor)
    for actual, expected in zip(target.parameters(), source.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    common = {}
    MegatronCheckpointer.load(tmp_path, common, load_common_state_only=True)
    assert common == {"extra_state": {"iteration": 3}}


def _run_worker(tmp_path, mode="gloo", *, world_size=4):
    processes = []
    deadline = monotonic() + 240
    try:
        for rank in range(world_size):
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "tests.gdcp.megatron_worker",
                        str(tmp_path),
                        mode,
                    ],
                    cwd=ROOT,
                    env=dict(
                        os.environ,
                        PYTHONPATH=str(ROOT),
                        OMP_NUM_THREADS="1",
                        LOCAL_RANK=str(rank),
                        WORLD_SIZE=str(world_size),
                    ),
                )
            )
        for process in processes:
            assert process.wait(timeout=max(1, deadline - monotonic())) == 0
    finally:
        for process in (worker for worker in processes if worker.poll() is None):
            process.terminate()
        for process in processes:
            process.wait(timeout=10)


def test_megatron_gloo_checkpoint_matrix(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch requires Gloo for the CPU exchange test")
    _run_worker(tmp_path)


def test_megatron_two_rank_gloo_regressions(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch requires Gloo for the CPU exchange test")
    _run_worker(tmp_path, world_size=2)


def test_real_megatron_gpt(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core")
    if torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available():
        pytest.skip("Megatron-Core 0.20.1 DistributedOptimizer requires CUDA tensors")
    _run_worker(tmp_path, "real")


def test_real_megatron_gpt_2gpu(tmp_path):
    import torch
    from torch.distributed.distributed_c10d import is_nccl_available

    if torch.cuda.device_count() < 2 or not is_nccl_available():
        pytest.skip(
            "Megatron-Core 0.20.1 DistributedOptimizer requires two CUDA devices with NCCL"
        )
    _run_worker(tmp_path, "real", world_size=2)
