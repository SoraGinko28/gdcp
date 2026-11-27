"""Megatron facade validation, TP/DP geometry and Gloo checkpoint coverage."""

import ctypes
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import cast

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


@pytest.mark.parametrize("loading", [False, True])
def test_megatron_streaming_accessor_lifecycle(monkeypatch, loading):
    torch = pytest.importorskip("torch")
    from gdcp import DataAccessorRequest
    from gdcp.adapters import _megatron_optimizer as adapter
    from gdcp.state import RankContext
    from gdtensor.builder import Err, Ok

    def unexpected(*args, **kwargs):
        pytest.fail("single-DP-rank optimizer invoked a collective")

    class NoCollectives:
        def vote(self, ok: bool) -> bool:
            unexpected()
            return ok

        def wait(self) -> None:
            unexpected()

    monkeypatch.setattr(adapter, "_WINDOW_BUDGET", 4)
    monkeypatch.setattr(adapter, "all_to_all_single", unexpected)
    tensors = {key: torch.zeros(2) for key in ("first", "last")}
    optimizer = SimpleNamespace(
        topology=SimpleNamespace(tp_rank=0, dp_cp_rank=0, dp_cp_size=1),
        ctx=RankContext(0, 2, NoCollectives()),
        transports={"dense": (None, torch.device("cpu"))},
        _coordinates=lambda _: (0, 0, 1),
        verify_key=lambda _: (),
        local={
            key: SimpleNamespace(fields={"main_param": tensor})
            for key, tensor in tensors.items()
        },
        transfers=lambda key, *_: [adapter.Transfer(key, 0, 0, 0, 0, 2)],
        target=lambda field: tensors[field.name],
        is_alias=lambda field: False,
        has_aliased=False,
    )
    fields = {
        key: adapter.OptimizerField(key, "main_param", 2, 2, 2) for key in tensors
    }
    request = DataAccessorRequest(
        "optimizer",
        "load" if loading else "save",
        {key: torch.empty_like(value, device="meta") for key, value in tensors.items()},
        dict.fromkeys(tensors, ((0, 8),)),
        lambda _key, offset, _size: offset,
    )
    stream = adapter.StreamingMegatronOptimizerAccessor(
        cast(adapter.OptimizerState, optimizer), fields, request
    )
    access = stream.write_from_buffer if loading else stream.read_to_buffer
    first, last = (
        SimpleNamespace(global_tensor_id=key, global_tensor_offset=0, size=8)
        for key in tensors
    )

    def callback(ptr, size):
        assert size == 8
        if loading:
            ctypes.memset(ptr, 0, size)
        return Ok(None)

    stream.finish()
    stream._gdcp_abort()
    assert type(access(first, callback)) is Err
    stream._gdcp_prepare_order(["last", "first"])
    stream._gdcp_prepare_order(["first", "last"])
    stream._gdcp_arm()
    with pytest.raises(RuntimeError, match="cannot reorder"):
        stream._gdcp_prepare_order(["last", "first"])
    assert type(access(first, callback)) is Ok
    assert type(access(last, callback)) is Ok
    assert type(access(first, callback)) is Err
    stream._gdcp_drain()
    stream.finish()
    stream._gdcp_abort()
    assert type(access(last, callback)) is Err


def test_megatron_single_rank_rejections(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "rejected"
    with pytest.raises(NotImplementedError, match="DistributedOptimizer"):
        MegatronCheckpointer.save(
            path, {"model": model, "optimizer": torch.optim.AdamW(model.parameters())}
        )
    for axis in ("pp", "cp", "gtp_remat", "expt_gtp_remat", "pos_embd"):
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


def test_megatron_rejects_unsupported_optimizer_contracts(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)

    class Lion(torch.optim.AdamW):
        pass

    class FullyShardedOptimizer:
        optimizer = torch.optim.AdamW(model.parameters())

    for wrapper, reason in (
        (
            SimpleNamespace(optimizer=torch.optim.SGD(model.parameters(), lr=0.1)),
            "Adam or AdamW",
        ),
        (SimpleNamespace(optimizer=Lion(model.parameters())), "Adam or AdamW"),
        (FullyShardedOptimizer(), "FullyShardedOptimizer"),
        (
            SimpleNamespace(
                optimizer=torch.optim.AdamW(model.parameters()),
                config=SimpleNamespace(use_precision_aware_optimizer=True),
            ),
            "precision-aware optimizer",
        ),
    ):
        with pytest.raises(NotImplementedError, match=reason):
            MegatronCheckpointer.save(tmp_path, {"model": model, "optimizer": wrapper})


def test_megatron_empty_optimizer_chain_round_trips(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    source = {"model": model, "optimizer": SimpleNamespace(chained_optimizers=[])}
    target = {
        "model": torch.nn.Linear(2, 2),
        "optimizer": SimpleNamespace(chained_optimizers=[]),
    }
    MegatronCheckpointer.save(tmp_path, source)
    MegatronCheckpointer.load(tmp_path, target)
    torch.testing.assert_close(target["model"].state_dict(), model.state_dict())


def test_megatron_optimizer_replica_digest_requires_all_participants():
    pytest.importorskip("torch")
    from gdcp.adapters._megatron_optimizer import _check_replica_digests

    key = ("parameter", "exp_avg", 0, 0)
    _check_replica_digests([{key: b"digest"}, {key: b"digest"}], {key: 2})
    with pytest.raises(
        ValueError, match="participant count differs.*parameter.exp_avg"
    ):
        _check_replica_digests([{key: b"digest"}, {}], {key: 2})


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
    assert _unwrap_model(wrapper) == (wrapper, model)
    assert _unwrap_model(model) == (model, model)
    MegatronCheckpointer.save(tmp_path, {"model": [wrapper]})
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
def test_megatron_accepts_moe_configuration(tmp_path, options):
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(2, 2)
    setattr(layer, "config", SimpleNamespace(**options))
    MegatronCheckpointer.save(
        tmp_path / "moe-config", {"model": torch.nn.Sequential(layer)}
    )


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


def _run_worker(tmp_path, mode="gloo", *, world_size=4, timeout=240):
    processes = []
    deadline = monotonic() + timeout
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


@pytest.mark.parametrize(
    ("mode", "world_size"),
    [("meta", 4), ("streaming", 4), ("streaming-faults", 4)],
)
def test_megatron_phase3_gloo(tmp_path, mode, world_size):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch requires Gloo for the CPU exchange test")
    _run_worker(tmp_path, mode, world_size=world_size)


def test_megatron_phase4a_gloo(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch requires Gloo for the pipeline exchange test")
    _run_worker(tmp_path, "phase4")


@pytest.mark.parametrize(
    ("mode", "world_size"), [("roundtrip", 4), ("replicas", 8), ("faults", 4)]
)
def test_megatron_phase5_gloo(tmp_path, mode, world_size):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch requires Gloo for MoE checkpointing")
    from tests.gdcp.megatron_worker import phase5_gloo_worker

    _spawn_gloo(torch, phase5_gloo_worker, tmp_path, mode, world_size)


@pytest.mark.parametrize(
    ("mode", "world_size"), [("multi-inst", 4), ("wide-inst", 8), ("nondist", 4)]
)
def test_megatron_phase6_gloo(tmp_path, mode, world_size):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch requires Gloo for Megatron optimizer checkpointing")
    from tests.gdcp.megatron_worker import phase6_gloo_worker

    _spawn_gloo(torch, phase6_gloo_worker, tmp_path, mode, world_size)


def _spawn_gloo(torch, worker, tmp_path, mode, world_size):
    context = torch.multiprocessing.spawn(
        worker,
        (str(tmp_path), world_size, mode),
        nprocs=world_size,
        join=False,
    )
    try:
        deadline = monotonic() + 240
        while not context.join(timeout=1):
            if monotonic() > deadline:
                pytest.fail(f"Megatron {mode} workers timed out")
    finally:
        for worker in context.processes:
            if worker.is_alive():
                worker.terminate()
        for worker in context.processes:
            worker.join(timeout=10)


@pytest.mark.parametrize(
    "expert_type", ["TEGroupedMLP", "GroupedMLP", "InferenceGroupedMLP", "UnknownMLP"]
)
def test_megatron_rejects_nonsequential_experts(tmp_path, expert_type):
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.moe = torch.nn.Module()
    model.moe.local_expert_indices = [0]
    model.moe.experts = type(expert_type, (torch.nn.Module,), {})()
    with pytest.raises(NotImplementedError, match=f"SequentialMLP, got {expert_type}"):
        MegatronCheckpointer.save(tmp_path, {"model": model})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"moe_latent_size": 16}, "latent projections"),
        ({"hierarchical_context_parallel_sizes": [2, 2]}, "hierarchical context"),
        ({"gtp_weight_remat_size": 2}, "GTP_REMAT"),
        ({"expert_gtp_weight_remat_size": 2}, "EXPT_GTP_REMAT"),
        ({"expert_gtp_remat_size": 2}, "EXPT_GTP_REMAT"),
    ],
)
def test_megatron_rejects_unsupported_moe_configuration(tmp_path, options, message):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(**options)
    with pytest.raises(NotImplementedError, match=message):
        MegatronCheckpointer.save(tmp_path, {"model": model})

    # Verify nested submodule configs without top-level config are also rejected.
    wrapper = torch.nn.Sequential(model)
    with pytest.raises(NotImplementedError, match="GTP|latent|hierarchical"):
        MegatronCheckpointer.save(tmp_path, {"model": wrapper})


def test_megatron_rejects_unrecognized_expert_parameter(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    model.weight.allreduce = False
    with pytest.raises(
        NotImplementedError, match="allreduce=False requires a SequentialMLP expert"
    ):
        MegatronCheckpointer.save(tmp_path, {"model": model})


def test_megatron_phase4a_rejections(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    with pytest.raises(
        NotImplementedError, match="virtual pipeline parallelism requires PP > 1"
    ):
        MegatronCheckpointer.save(tmp_path, {"model": [model, model]})
    setattr(model, "config", SimpleNamespace(mtp_num_layers=1))
    with pytest.raises(NotImplementedError, match="MTP"):
        MegatronCheckpointer.save(tmp_path, {"model": model})
    setattr(model, "config", SimpleNamespace(num_query_groups=3, num_attention_heads=8))
    with pytest.raises(NotImplementedError, match="num_query_groups=3"):
        MegatronCheckpointer.save(tmp_path, {"model": model})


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


@pytest.mark.parametrize("case", ["split", "merge", "bias"])
def test_real_megatron_moe_4gpu(tmp_path, case):
    torch = pytest.importorskip("torch")
    if os.environ.get("GDCP_RUN_MEGATRON_TESTS") != "1":
        pytest.skip("set GDCP_RUN_MEGATRON_TESTS=1 to run the Megatron MoE GPU matrix")
    if torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available():
        pytest.skip("Megatron MoE checkpointing requires four CUDA devices with NCCL")
    pytest.importorskip("megatron.core")
    _run_worker(tmp_path, f"real-moe:{case}", timeout=240)


@pytest.mark.parametrize(
    ("family", "variant"),
    [
        ("multi-inst", "dense"),
        ("multi-inst", "moe"),
        ("nondist", "bf16"),
        ("nondist", "fp16"),
        ("nondist", "fp32-moe"),
    ],
)
def test_real_megatron_optimizer_4gpu(tmp_path, family, variant):
    torch = pytest.importorskip("torch")
    if os.environ.get("GDCP_RUN_MEGATRON_TESTS") != "1":
        pytest.skip(
            "set GDCP_RUN_MEGATRON_TESTS=1 to run the Megatron optimizer GPU matrix"
        )
    if torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available():
        pytest.skip(
            "Megatron optimizer checkpointing requires four CUDA devices with NCCL"
        )
    pytest.importorskip("megatron.core")
    _run_worker(tmp_path, f"real-opt:{family}:{variant}", timeout=480)


@pytest.mark.parametrize("loading", [False, True])
def test_admit_arm_rank_local_failure_no_vote_shift(loading):
    from concurrent.futures import ThreadPoolExecutor

    from gdcp import core
    from gdcp.state import RankContext
    from gdtensor_conn.coord import ThreadCoordinator

    coordinator = ThreadCoordinator(2, timeout=5)
    disarmed = []

    class FakeAccessor:
        def __init__(self, rank):
            self.rank = rank
            self.armed = False

        def _gdcp_arm(self):
            if self.rank == 0:
                raise MemoryError("injected arm failure")
            self.armed = True

        def _gdcp_disarm(self):
            if self.armed:
                self.armed = False
                disarmed.append(self.rank)

        def _gdcp_abort(self):
            if self.armed:
                raise AssertionError("disarmed accessor must not cast an abort vote")

    def run(rank):
        ctx = RankContext(rank, 2, coordinator)
        accessor = FakeAccessor(rank)
        expected = MemoryError if rank == 0 else RuntimeError
        with pytest.raises(expected):
            core._admit_arm(ctx, accessor)
        accessor._gdcp_abort()
        # A following vote confirms both ranks remain synchronized.
        assert coordinator.vote(True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))
    assert disarmed == [1]


def test_dcp_begin_save_rank0_unlink_failure_no_deadlock(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from gdcp import core
    from gdcp.adapters import dcp
    from gdcp.adapters.torch_access import TorchAccessor
    from gdcp.state import CheckpointState, Component, RankContext
    from gdtensor.builder import (
        ArrangedMesh,
        DTensorTable,
        Err,
        GlobalTensorMeta,
        NaiveDTensor,
        NamedDTensor,
        Replicate,
    )
    from gdtensor.tag import WorldSize
    from gdtensor_conn.coord import ThreadCoordinator

    real_unlink = Path.unlink

    def faulty_unlink(self, missing_ok=False):
        if self.name == ".metadata":
            raise PermissionError("injected .metadata unlink error")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", faulty_unlink)
    coordinator = ThreadCoordinator(2, timeout=5)
    weight = torch.arange(4, dtype=torch.float32)

    def run(rank):
        ctx = RankContext(rank, 2, coordinator)
        table = DTensorTable(
            [
                NamedDTensor(
                    "weight",
                    NaiveDTensor(
                        GlobalTensorMeta([4], "F32", 4),
                        [Replicate()],
                        ArrangedMesh(WorldSize(2)),
                    ),
                )
            ]
        )
        state = CheckpointState(
            components=[
                Component("model", table, TorchAccessor({"weight": weight}, {}))
            ]
        )
        result = core.save(
            tmp_path / "ckpt",
            state,
            ctx,
            policy=dcp.DcpPolicy(),
            backend=dcp.DcpBackend(),
        )
        assert type(result) is Err
        assert coordinator.vote(True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))


def test_agree_reports_allows_differing_tp_intervals_on_load():
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter
    from gdtensor.builder import Replicate

    specs = {"norm": SimpleNamespace(local_shape=(8,), tp=Replicate())}
    owners = {"norm": (0,)}
    cells = {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 0): 2, (0, 1, 1): 3}
    splits = {0: (0, 3), 1: (3, 8), 2: (0, 4), 3: (4, 8)}
    reports = []
    for rank in range(4):
        start, end = splits[rank]
        shard = adapter.ShardRecord(
            0, 0, start, end, {"main_param": torch.float32}, None, False
        )
        reports.append(
            adapter.OptimizerReport(
                {"norm": shard},
                [[{"lr": 1e-3}]],
                [None],
                ["AdamW"],
                {"norm": "dense"},
                {"dense": (None, "cpu")},
                ["dense"],
            )
        )
    topology = SimpleNamespace(
        pp_rank=0,
        pp_size=1,
        tp_rank=0,
        tp_size=2,
        dp_cp_size=2,
        ep_rank=0,
        ep_size=1,
        etp_rank=0,
        etp_size=2,
        edp_size=2,
    )
    expert_cells = {(p, 0, t, d): rank for (p, t, d), rank in cells.items()}
    with pytest.raises(ValueError, match="different DP shard intervals"):
        adapter._agree_reports(
            reports, cells, expert_cells, False, specs, owners, topology, False
        )
    records, *_ = adapter._agree_reports(
        reports, cells, expert_cells, True, specs, owners, topology, False
    )
    assert [(r["norm"].start, r["norm"].end) for r in records] == [(0, 3), (3, 8)]


def test_meta_grad_scaler_loads_concrete_cpu_scalar():
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter

    class MetaScaler:
        def __init__(self):
            self.scale = torch.empty((1,), dtype=torch.float32, device="meta")
            self.loaded = None

        def state_dict(self):
            return {"scale": self.scale, "growth_tracker": 0}

        def load_state_dict(self, state):
            self.loaded = state

    scaler = MetaScaler()
    with pytest.raises(ValueError, match="grad_scaler must be concrete"):
        adapter._portable(scaler.state_dict(), "grad_scaler")
    structure = adapter._portable(scaler.state_dict(), "grad_scaler", allow_meta=True)
    assert structure == {"scale": None, "growth_tracker": 0}

    child = SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[]), grad_scaler=scaler
    )
    adapter._restore_child(child, [], {"scale": 64.0, "growth_tracker": 3})
    assert scaler.loaded is not None
    assert scaler.loaded["scale"].device.type == "cpu"
    assert scaler.loaded["scale"].shape == (1,)
    assert scaler.loaded["scale"].dtype == torch.float32
    assert scaler.loaded["scale"].item() == 64.0
    assert scaler.loaded["growth_tracker"] == 3


def test_fields_orders_aliased_fp32_masters_first():
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter

    opt = object.__new__(adapter.OptimizerState)
    opt.parameters = {
        "a_non_aliased": torch.nn.Parameter(torch.zeros(4, dtype=torch.float32)),
        "z_aliased": torch.nn.Parameter(torch.zeros(4, dtype=torch.float32)),
    }
    opt.specs = {
        name: SimpleNamespace(local_shape=tuple(param.shape), dtype=param.dtype)
        for name, param in opt.parameters.items()
    }
    opt.aliased_names = {"z_aliased"}
    opt.topology = SimpleNamespace(pp_rank=0, tp_rank=0, dp_cp_size=1, dp_cp_rank=0)
    opt.owners = dict.fromkeys(opt.parameters, (0,))
    opt.domains = dict.fromkeys(opt.parameters, "dense")
    opt.instances, opt.distributed = 1, True
    schema = {
        "parameters": {
            name: {"fields": {"exp_avg": "F32", "main_param": "F32"}, "step": 1}
            for name in opt.parameters
        }
    }
    fields = opt._fields(schema, loading=True)
    keys = list(fields)
    assert keys[0] == "state.z_aliased.main_param"
    _, _, legacy_order = adapter._window_plan(
        keys,
        fields,
        lambda field: (
            field.field == adapter._MASTER and field.name in opt.aliased_names
        ),
        64,
        64,
    )
    assert legacy_order is False


def test_megatron_extra_state_serialization_failure_no_vote_shift(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    from concurrent.futures import ThreadPoolExecutor
    from threading import local

    from gdcp.adapters import megatron
    from gdcp.state import RankContext
    from gdtensor_conn.coord import ThreadCoordinator

    coordinator = ThreadCoordinator(2, timeout=5)
    current = local()
    monkeypatch.setattr(
        megatron,
        "gather",
        lambda ctx, value: [value] * ctx.world_size,
    )

    def run(rank):
        current.value = RankContext(rank, 2, coordinator)
        extra = {"bad": lambda x: x} if rank == 0 else {"step": 1}
        expected = Exception if rank == 0 else RuntimeError
        with pytest.raises(expected):
            megatron.save_checkpoint(
                tmp_path / "ckpt",
                {"extra_state": extra},
                context_fn=lambda process_group=None: current.value,
            )
        # Subsequent vote verifies zero shifted votes after rank-local extra_state failure.
        assert coordinator.vote(True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))


def test_megatron_rejects_mismatched_vpp_chunk_groups(monkeypatch):
    torch = pytest.importorskip("torch")
    from gdcp.adapters import megatron
    from gdcp.state import RankContext

    group_a, group_b = object(), object()
    group_pp = object()
    ranks_map = {group_a: [0, 1], group_b: [1, 0], group_pp: [0, 2]}
    monkeypatch.setattr(megatron, "get_process_group_ranks", lambda g: ranks_map[g])
    monkeypatch.setattr(megatron, "get_world_size", lambda g: len(ranks_map[g]))

    chunk0 = torch.nn.Linear(2, 2)
    chunk1 = torch.nn.Linear(2, 2)
    setattr(chunk0, "pg_collection", SimpleNamespace(tp=group_a, pp=group_pp))
    setattr(chunk1, "pg_collection", SimpleNamespace(tp=group_b, pp=group_pp))

    ctx = RankContext(0, 4)
    with pytest.raises(ValueError, match="disagree on TP process group membership"):
        megatron._topology(ctx, [(chunk0, chunk0), (chunk1, chunk1)], None)


def test_owned_digest_chunks_custom_accessor_reads(monkeypatch):
    from gdcp.adapters import access_checks

    monkeypatch.setattr(access_checks, "_DIGEST_CHUNK", 4)
    payload_a = bytearray(b"abcdefghijkl")
    payload_b = bytearray(b"abcdefghijkX")

    def make_component(buf):
        seen = []

        class ChunkedAccessor:
            def read_to_buffer(self, rng, callback):
                assert rng.size <= 4
                seen.append((rng.global_tensor_offset, rng.size))
                view = (ctypes.c_ubyte * rng.size).from_buffer(
                    buf, rng.global_tensor_offset
                )
                return callback(ctypes.addressof(view), rng.size)

        request = SimpleNamespace(ownership={"k": ((0, len(buf)),)})
        return SimpleNamespace(
            source_accessor=None,
            accessor=ChunkedAccessor(),
            data_request=request,
        ), seen

    comp_a, seen_a = make_component(payload_a)
    comp_b, seen_b = make_component(payload_b)
    assert seen_a == [] and seen_b == []
    digest_a = access_checks.owned_digest(comp_a, "k")
    digest_b = access_checks.owned_digest(comp_b, "k")
    assert seen_a == [(0, 4), (4, 4), (8, 4)]
    assert digest_a != digest_b


def test_merged_optimizer_routed_replica_unequal_cuts_uses_canonical_check():
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter
    from gdtensor.builder import Replicate

    name = "decoder.layers.0.mlp.experts.local_experts.0.linear_fc2.bias"
    specs = {name: SimpleNamespace(local_shape=(4,), tp=Replicate())}
    owners = {name: ((0, 0),)}
    cells = {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 0): 2, (0, 1, 1): 3}
    expert_cells = {(0, 0, 0, 0): 0, (0, 0, 0, 1): 1, (0, 0, 1, 0): 2, (0, 0, 1, 1): 3}
    splits = {0: (0, 2), 1: (2, 4), 2: (0, 3), 3: (3, 4)}
    reports = []
    for rank in range(4):
        start, end = splits[rank]
        shard = adapter.ShardRecord(
            0, 0, start, end, {"main_param": torch.float32}, None, False
        )
        reports.append(
            adapter.OptimizerReport(
                {name: shard},
                [[{"lr": 1e-3, "is_expert_parallel": False}]],
                [None],
                ["AdamW"],
                {name: "dense"},
                {"dense": (None, "cpu")},
                ["dense"],
            )
        )
    topology = SimpleNamespace(
        pp_rank=0,
        pp_size=1,
        tp_rank=0,
        tp_size=2,
        dp_cp_size=2,
        ep_rank=0,
        ep_size=1,
        etp_rank=0,
        etp_size=2,
        edp_rank=0,
        edp_size=2,
    )
    _, _, _, _, canonical_check, *_ = adapter._agree_reports(
        reports, cells, expert_cells, False, specs, owners, topology, False
    )
    assert canonical_check == {name}


def test_replicated_verify_vote_allocation_failure_does_not_strand_peer():
    pytest.importorskip("torch")
    from concurrent.futures import ThreadPoolExecutor

    from gdcp.adapters import _megatron_optimizer as adapter
    from gdcp.state import RankContext
    from gdtensor_conn.coord import ThreadCoordinator

    base = ThreadCoordinator(2, timeout=5)
    failed = [False]

    class FlakyVoteCoordinator:
        def __init__(self, rank):
            self.rank = rank

        def vote(self, ok):
            if self.rank == 0 and not failed[0]:
                failed[0] = True
                raise MemoryError("injected vote tensor OOM")
            return base.vote(ok)

    def run(rank):
        opt = SimpleNamespace(
            ctx=RankContext(rank, 2, FlakyVoteCoordinator(rank)),
            has_aliased=True,
            legacy_order=lambda *_a: False,
        )
        req = SimpleNamespace(mode="load")
        acc = adapter.ReplicatedMegatronOptimizerAccessor(opt, {}, req, global_fields={})
        acc._gdcp_prepare_order([])
        acc._gdcp_arm()
        expected = MemoryError if rank == 0 else RuntimeError
        with pytest.raises(expected):
            try:
                acc._gdcp_drain()
            except BaseException:
                acc._gdcp_abort()
                raise
        assert base.vote(True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))


def test_mixed_wrapper_rejects_unmapped_trainable_parameter():
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter

    mapped = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    master = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    unmapped = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    inner = torch.optim.AdamW([{"params": [master, unmapped], "lr": 1e-3}])
    child = SimpleNamespace(
        float16_groups=[[mapped]],
        fp32_from_float16_groups=[[master]],
        fp32_from_fp32_groups=[[]],
        optimizer=inner,
    )
    with pytest.raises(ValueError, match="missing from wrapper maps"):
        list(adapter._replicated_parameters(child, inner, "mixed"))
