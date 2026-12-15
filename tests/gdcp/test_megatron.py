"""Megatron facade validation, TP/DP geometry and Gloo checkpoint coverage."""

import ctypes
import io
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import NoReturn, cast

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

    def unexpected(*args, **kwargs) -> NoReturn:
        pytest.fail("single-DP-rank optimizer invoked a collective")

    class NoCollectives:
        def vote(self, ok: bool) -> bool:
            unexpected()

        def wait(self) -> None:
            unexpected()

    monkeypatch.setattr(adapter, "_WINDOW_BUDGET", 4)
    monkeypatch.setattr(adapter.dist, "all_to_all_single", unexpected)
    monkeypatch.setattr(adapter.dist, "all_gather", unexpected)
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
    first_window = stream._canonical
    assert first_window is not None
    assert type(access(last, callback)) is Ok
    assert stream._canonical is not None
    assert stream._canonical.data_ptr() == first_window.data_ptr()
    assert type(access(first, callback)) is Err
    stream._gdcp_drain()
    assert stream._host is None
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
    with pytest.raises(NotImplementedError, match="Adam or AdamW or TE FusedAdam"):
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
    saved = read_manifest(tmp_path).storage_view["model"]["d_tensor_table"][
        "named_d_tensors"
    ]
    assert {item["global_tensor_id"] for item in saved} == {"bias", "module.weight"}
    with pytest.raises(NotImplementedError, match="Megatron FSDP"):
        _unwrap_model(DistributedDataParallel(FullyShardedDataParallel(model)))


@pytest.mark.parametrize("fmt", ["safetensors", "dcp", "hf"])
@pytest.mark.parametrize("carrier", ["u8", "bytesio"])
def test_megatron_transformer_engine_extra_state(tmp_path, fmt, carrier):
    torch = pytest.importorskip("torch")
    from gdcp.adapters.megatron import MegatronAdapter
    from gdcp.state import RankContext

    class Model(torch.nn.Linear):
        def get_extra_state(self):
            return self.extra

        def set_extra_state(self, value):
            self.extra = value

    def make(value):
        layer = Model(2, 2)
        layer.extra = value
        return torch.nn.Sequential(layer)

    empty = torch.empty(0, dtype=torch.uint8) if carrier == "u8" else io.BytesIO()
    value = (
        torch.tensor([3, 254, 9], dtype=torch.uint8)
        if carrier == "u8"
        else io.BytesIO(b"\x03\xfe\x09")
    )
    first = make(empty)
    adapter = MegatronAdapter()
    component = adapter.describe({"model": first}, RankContext(0, 1, None)).components[
        0
    ]
    assert component.objects == {"aliases": {}, "_gdcp_megatron_model": 1}
    MegatronCheckpointer.save(
        tmp_path / "empty", {"model": first}, checkpoint_format=fmt
    )
    active = make(value)
    original = active[0].weight.detach().clone()
    with pytest.raises(ValueError, match="active target TransformerEngine"):
        MegatronCheckpointer.load(tmp_path / "empty", {"model": active})
    torch.testing.assert_close(active[0].weight, original, atol=0, rtol=0)

    MegatronCheckpointer.save(
        tmp_path / "filled", {"model": active}, checkpoint_format=fmt
    )
    MegatronCheckpointer.load(tmp_path / "filled", {"model": first})
    assert type(first[0].extra) is type(value)
    if carrier == "u8":
        assert isinstance(first[0].extra, torch.Tensor)
        assert first[0].extra.device.type == "cpu"
        assert torch.equal(first[0].extra, value)
    else:
        assert first[0].extra.getvalue() == value.getvalue()


@pytest.mark.parametrize("bad", ["dtype", "shape", "noncontiguous", "other"])
def test_megatron_rejects_invalid_transformer_engine_extra_state(tmp_path, bad):
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Linear):
        def get_extra_state(self):
            return {
                "dtype": torch.zeros(0),
                "shape": torch.zeros(1, 1, dtype=torch.uint8),
                "noncontiguous": torch.zeros(4, dtype=torch.uint8)[::2],
                "other": {},
            }[bad]

    with pytest.raises(
        NotImplementedError, match="TransformerEngine _extra_state carrier"
    ):
        MegatronCheckpointer.save(tmp_path, {"model": Model(2, 2)})


@pytest.mark.parametrize("bias", [False, True])
def test_megatron_dense_te_layout(bias):
    torch = pytest.importorskip("torch")
    from gdcp.adapters.megatron import Topology, _model_tensors
    from gdtensor.builder import Replicate, Shard, StridedShard

    def module(kind):
        return type(kind, (torch.nn.Module,), {})()

    def param(shape, dim=None):
        weight = torch.nn.Parameter(torch.zeros(shape))
        if dim is not None:
            weight.tensor_model_parallel = True
            weight.partition_dim = dim
        return weight

    def fused(rows):
        layer = module("TELayerNormColumnParallelLinear")
        layer.weight = param((rows, 8), 0)
        layer.bias = param((rows,), 0) if bias else torch.empty(0)
        layer.layer_norm_weight = param((8,))
        if bias:
            layer.layer_norm_bias = param((8,))
        return layer

    root = torch.nn.Module()
    root.attention = torch.nn.Module()
    root.attention.config = SimpleNamespace(
        num_attention_heads=4, num_query_groups=2, kv_channels=2
    )
    root.attention.linear_qkv = fused(8)
    root.attention.core_attention = module("TEDotProductAttention")
    root.attention.core_attention.softmax_type = "vanilla"
    root.mlp = torch.nn.Module()
    root.mlp.config = SimpleNamespace(gated_linear_unit=True)
    root.mlp.linear_fc1 = fused(12)
    root.mlp.linear_fc2 = module("TERowParallelLinear")
    root.mlp.linear_fc2.weight = param((8, 6), 1)
    root.linear = module("TELinear")
    root.linear.weight = param((8, 8))
    root.norm = module("TENorm")
    root.norm.weight = param((8,))
    topology = Topology((0, 1), (0,), (0,), (0,), (0,), None, 0, (0,), (0, 1), (0,))

    _, _, (dense, _), _, _, _ = _model_tensors([(root, root)], topology, False)
    specs = dict(dense[0])
    assert specs["attention.linear_qkv.weight"].tp == Shard(0)
    assert specs["attention.linear_qkv.weight"].shape == [16, 8]
    assert specs["mlp.linear_fc1.weight"].tp == StridedShard(0, 2)
    assert specs["mlp.linear_fc2.weight"].tp == Shard(1)
    for name in (
        "linear.weight",
        "norm.weight",
        "mlp.linear_fc1.layer_norm_weight",
        "attention.linear_qkv.layer_norm_weight",
    ):
        assert specs[name].tp == Replicate()
    if bias:
        assert specs["mlp.linear_fc1.bias"].tp == StridedShard(0, 2)
        assert specs["mlp.linear_fc1.layer_norm_bias"].tp == Replicate()
        assert specs["attention.linear_qkv.bias"].tp == Shard(0)
    else:
        assert (
            "mlp.linear_fc1.bias" not in specs
            and "attention.linear_qkv.bias" not in specs
        )


@pytest.mark.parametrize(
    "feature",
    [
        "softmax_module",
        "softmax_config",
        "fp8_param_gather",
        "use_transformer_engine_op_fuser",
        "_with_fused_impl",
        "quantized",
    ],
)
def test_megatron_rejects_unsupported_te_model(tmp_path, feature):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace()
    if feature == "quantized":

        class Float8Tensor(torch.nn.Parameter):
            pass

        model.weight = Float8Tensor(torch.zeros_like(model.weight))
        match = "quantized parameters"
    elif feature.startswith("softmax"):
        setattr(
            model if feature == "softmax_module" else model.config,
            "softmax_type",
            "learnable",
        )
        match = "vanilla softmax_type"
    else:
        setattr(model if feature.startswith("_") else model.config, feature, True)
        match = "fp8_param_gather|op fuser"
    with pytest.raises(NotImplementedError, match=match):
        MegatronCheckpointer.save(tmp_path, {"model": model})


def test_megatron_rejects_incompatible_te_fused_adam(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter
    from tests.gdcp.megatron_worker import FusedAdam

    package = "transformer_engine.pytorch.optimizers"
    monkeypatch.delitem(sys.modules, package, raising=False)
    with monkeypatch.context() as absent:

        def import_missing(name):
            raise ModuleNotFoundError(
                "No module named 'transformer_engine'", name="transformer_engine"
            )

        absent.setattr(adapter, "import_module", import_missing)
        assert not adapter._is_te_fused_adam(
            FusedAdam([torch.nn.Parameter(torch.ones(1))])
        )
    monkeypatch.setitem(sys.modules, package, SimpleNamespace(FusedAdam=object))
    assert not adapter._is_te_fused_adam(FusedAdam([torch.nn.Parameter(torch.ones(1))]))
    monkeypatch.setitem(sys.modules, package, SimpleNamespace(FusedAdam=FusedAdam))

    model = torch.nn.Linear(2, 2)
    inner = FusedAdam(model.parameters())
    source = {"model": model, "optimizer": SimpleNamespace(optimizer=inner)}
    MegatronCheckpointer.save(tmp_path / "te", source)
    adam = torch.optim.AdamW(model.parameters())
    torch_state = {"model": model, "optimizer": SimpleNamespace(optimizer=adam)}
    MegatronCheckpointer.save(tmp_path / "torch", torch_state)
    with pytest.raises(ValueError, match="incompatible saved optimizer class"):
        MegatronCheckpointer.load(tmp_path / "te", torch_state)
    with pytest.raises(ValueError, match="incompatible saved optimizer class"):
        MegatronCheckpointer.load(tmp_path / "torch", source)
    inner.adam_w_mode = 0
    with pytest.raises(ValueError, match="incompatible saved optimizer class"):
        MegatronCheckpointer.load(tmp_path / "te", source)
    for option, match in (("capturable", "capturable"), ("amsgrad", "AMSGrad")):
        with (
            monkeypatch.context() as invalid,
            pytest.raises(NotImplementedError, match=match),
        ):
            invalid.setattr(inner, option, True, raising=False)
            MegatronCheckpointer.save(tmp_path / "invalid", source)
    wrapper = source["optimizer"]
    wrapper.config = SimpleNamespace(optimizer_cpu_offload=True)
    with pytest.raises(NotImplementedError, match="CPU offload"):
        MegatronCheckpointer.save(tmp_path / "invalid", source)
    wrapper.config = SimpleNamespace(
        use_precision_aware_optimizer=True,
        use_precision_aware_optimizer_no_fp8_or_ds_fp8=True,
    )
    with pytest.raises(NotImplementedError, match="precision-aware optimizer"):
        MegatronCheckpointer.save(tmp_path / "invalid", source)


def test_megatron_torch_optimizer_preserves_phase6_schema(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp.desc import read_objects

    model = torch.nn.Linear(2, 2, bias=False)
    inner = torch.optim.AdamW(model.parameters())
    inner.state[model.weight] = {
        "step": torch.tensor(3.0),
        "exp_avg": torch.full_like(model.weight, 0.125),
        "exp_avg_sq": torch.full_like(model.weight, 0.25),
    }
    MegatronCheckpointer.save(
        tmp_path,
        {"model": model, "optimizer": SimpleNamespace(optimizer=inner)},
        checkpoint_format="hf",
    )
    objects = read_objects(tmp_path / "optimizer.json")["optimizer"]
    assert objects["_gdcp_megatron_optimizer"] == {
        "version": 1,
        "classes": ["AdamW"],
        "group_counts": [1],
        "grad_scalers": [None],
        "parameters": {
            "weight": {
                "fields": {"exp_avg": "F32", "exp_avg_sq": "F32", "main_param": "F32"},
                "step": 3.0,
            }
        },
    }
    target = torch.nn.Linear(2, 2, bias=False)
    fresh = torch.optim.AdamW(target.parameters())
    MegatronCheckpointer.load(
        tmp_path, {"model": target, "optimizer": SimpleNamespace(optimizer=fresh)}
    )
    torch.testing.assert_close(inner.state_dict(), fresh.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("violation", "message"),
    [
        ("moe_use_grouped_tensor", "grouped tensor"),
        ("moe_mlp_glu_interleave_size", "GLU interleave"),
        ("moe_single_grouped_weight", "separate expert weights"),
        ("moe_single_grouped_bias", "separate expert weights"),
        ("indices", "local_expert_indices"),
        ("num_local_experts", "num_local_experts"),
        ("num_gemms", "num_gemms"),
        ("missing_weight", "weight or bias slots"),
        ("stray_bias", "weight or bias slots"),
    ],
)
def test_megatron_rejects_invalid_te_grouped_layout(tmp_path, violation, message):
    torch = pytest.importorskip("torch")
    from tests.gdcp.megatron_worker import MoELayer, TEGroupedLinear, TEGroupedMLP

    model = MoELayer()
    model.local_expert_indices = [0, 1]
    model.config = SimpleNamespace(num_moe_experts=2)
    model.experts = experts = TEGroupedMLP()
    experts.num_local_experts = 2
    experts.linear_fc1 = first = TEGroupedLinear(2)
    experts.linear_fc2 = TEGroupedLinear(2)
    for linear in (first, experts.linear_fc2):
        for i in range(2):
            setattr(linear, f"weight{i}", torch.nn.Parameter(torch.ones(4, 4)))
    if violation == "indices":
        model.local_expert_indices = [0, 0]
    elif violation == "num_local_experts":
        experts.num_local_experts = 1
    elif violation == "num_gemms":
        first.num_gemms = 1
    elif violation == "missing_weight":
        del first.weight1
    elif violation == "stray_bias":
        first.bias2 = torch.nn.Parameter(torch.ones(4))
    else:
        setattr(model.config, violation, True)
    with pytest.raises((ValueError, NotImplementedError), match=message):
        MegatronCheckpointer.save(tmp_path, {"model": model})


@pytest.mark.parametrize(
    "violation", ["base64", "carrier", "domain", "unknown", "incomplete"]
)
def test_megatron_preflights_te_grouped_extra_state(violation):
    torch = pytest.importorskip("torch")
    from gdcp.adapters.megatron import MegatronAdapter
    from gdcp.state import RankContext
    from tests.gdcp.megatron_worker import MoELayer, TEGroupedLinear, TEGroupedMLP

    model = MoELayer()
    model.local_expert_indices = [0, 1]
    model.config = SimpleNamespace(num_moe_experts=2)
    model.experts = experts = TEGroupedMLP()
    experts.num_local_experts = 2
    experts.linear_fc1 = TEGroupedLinear(2)
    experts.linear_fc2 = TEGroupedLinear(2)
    for linear in (experts.linear_fc1, experts.linear_fc2):
        for i in range(2):
            setattr(linear, f"weight{i}", torch.nn.Parameter(torch.ones(4, 4)))
    experts.linear_fc1.extra = io.BytesIO(b"abcd")
    ctx = RankContext(0, 1)
    state = {"model": model}
    model_objects = MegatronAdapter().describe(state, ctx).components[0].objects
    entries = model_objects["te_extra_state"]
    keys = list(entries)
    assert len(keys) == 2
    experts.linear_fc1.extra = io.BytesIO()
    target = MegatronAdapter(loading=True)
    target.describe(state, ctx)
    if violation == "base64":
        entries[keys[0]]["b64"] = "!!!"
    elif violation == "carrier":
        entries[keys[0]]["fmt"] = "pickle"
    elif violation == "domain":
        entries[keys[0]]["domain"] = "dense"
    elif violation == "unknown":
        entries["unknown._extra_state"] = entries[keys[0]]
    else:
        del entries[keys[0]]
    with pytest.raises(ValueError, match="TransformerEngine|TEGroupedLinear"):
        target.prepare_restore(state, {"model": model_objects})
    assert experts.linear_fc1.extra.getvalue() == b""
    assert experts.linear_fc1.loaded_keys is None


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


@pytest.mark.parametrize("mode", ["model", "standard", "precision"])
def test_megatron_phase7_gloo(tmp_path, mode):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Megatron TransformerEngine stand-ins require Gloo")
    from tests.gdcp.megatron_worker import phase7_gloo_worker

    _spawn_gloo(torch, phase7_gloo_worker, tmp_path, mode, 4)


def _wait_gloo_context(context, mode, timeout=240):
    deadline = monotonic() + timeout
    while not context.join(timeout=1):
        if monotonic() > deadline:
            pytest.fail(f"Megatron {mode} workers timed out")


def _cleanup_gloo_processes(processes):
    for worker in processes:
        if worker.is_alive():
            worker.terminate()
    for worker in processes:
        worker.join(timeout=10)


def _spawn_gloo(torch, worker, tmp_path, mode, world_size):
    context = torch.multiprocessing.spawn(
        worker,
        (str(tmp_path), world_size, mode),
        nprocs=world_size,
        join=False,
    )
    try:
        _wait_gloo_context(context, mode)
    finally:
        _cleanup_gloo_processes(context.processes)


@pytest.mark.parametrize(
    "expert_type", ["GroupedMLP", "InferenceGroupedMLP", "UnknownMLP"]
)
def test_megatron_rejects_nonsequential_experts(tmp_path, expert_type):
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.moe = torch.nn.Module()
    model.moe.local_expert_indices = [0]
    model.moe.experts = type(expert_type, (torch.nn.Module,), {})()
    with pytest.raises(NotImplementedError, match=f"TEGroupedMLP, got {expert_type}"):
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


@pytest.mark.cuda
def test_real_megatron_gpt(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core")
    if torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available():
        pytest.skip("Megatron-Core 0.20.1 DistributedOptimizer requires CUDA tensors")
    _run_worker(tmp_path, "real")


@pytest.mark.cuda
def test_real_megatron_gpt_2gpu(tmp_path):
    import torch
    from torch.distributed.distributed_c10d import is_nccl_available

    if torch.cuda.device_count() < 2 or not is_nccl_available():
        pytest.skip(
            "Megatron-Core 0.20.1 DistributedOptimizer requires two CUDA devices with NCCL"
        )
    _run_worker(tmp_path, "real", world_size=2)


@pytest.mark.parametrize("case", ["split", "merge", "bias"])
@pytest.mark.cuda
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
@pytest.mark.cuda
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


@pytest.mark.parametrize(
    "mode",
    ["te-dense-std", "te-grouped-moe", "te-precision-aware", "te-extra-state-gpu"],
)
@pytest.mark.cuda
def test_real_megatron_te_4gpu(tmp_path, mode):
    torch = pytest.importorskip("torch")
    if os.environ.get("GDCP_RUN_MEGATRON_TESTS") != "1":
        pytest.skip(
            "set GDCP_RUN_MEGATRON_TESTS=1 to run the TransformerEngine GPU matrix"
        )
    if torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available():
        pytest.skip(
            "Megatron TransformerEngine checkpointing requires four CUDA devices with NCCL"
        )
    pytest.importorskip("transformer_engine.pytorch", exc_type=ImportError)
    pytest.importorskip("megatron.core")
    _run_worker(tmp_path, mode, timeout=480)


class _ArmFailureAccessor:
    def __init__(self, rank, disarmed):
        self.rank = rank
        self.disarmed = disarmed
        self.armed = False

    def _gdcp_arm(self):
        if self.rank == 0:
            raise MemoryError("injected arm failure")
        self.armed = True

    def _gdcp_disarm(self):
        if self.armed:
            self.armed = False
            self.disarmed.append(self.rank)

    def _gdcp_abort(self):
        if self.armed:
            raise AssertionError("disarmed accessor must not cast an abort vote")


@pytest.mark.parametrize("loading", [False, True])
def test_admit_arm_rank_local_failure_no_vote_shift(loading):
    from concurrent.futures import ThreadPoolExecutor

    from gdcp import core
    from gdcp.state import RankContext
    from gdtensor_conn.coord import ThreadCoordinator

    coordinator = ThreadCoordinator(2, timeout=5)
    disarmed = []

    def run(rank):
        ctx = RankContext(rank, 2, coordinator)
        accessor = _ArmFailureAccessor(rank, disarmed)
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
                {"dense": (f"dp-{rank // 2}", "cpu")},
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
    monkeypatch.setattr(
        megatron.dist, "get_process_group_ranks", lambda g: ranks_map[g]
    )
    monkeypatch.setattr(megatron.dist, "get_world_size", lambda g: len(ranks_map[g]))

    chunk0 = torch.nn.Linear(2, 2)
    chunk1 = torch.nn.Linear(2, 2)
    setattr(chunk0, "pg_collection", SimpleNamespace(tp=group_a, pp=group_pp))
    setattr(chunk1, "pg_collection", SimpleNamespace(tp=group_b, pp=group_pp))

    ctx = RankContext(0, 4)
    with pytest.raises(ValueError, match="disagree on TP process group membership"):
        megatron._topology(ctx, [(chunk0, chunk0), (chunk1, chunk1)], None)


class _ChunkedDigestAccessor:
    def __init__(self, buf, seen):
        self.buf = buf
        self.seen = seen

    def read_to_buffer(self, rng, callback):
        assert rng.size <= 4
        self.seen.append((rng.global_tensor_offset, rng.size))
        view = (ctypes.c_ubyte * rng.size).from_buffer(
            self.buf, rng.global_tensor_offset
        )
        return callback(ctypes.addressof(view), rng.size)


def test_owned_digest_chunks_custom_accessor_reads(monkeypatch):
    from gdcp.adapters import access_checks

    monkeypatch.setattr(access_checks, "_DIGEST_CHUNK", 4)
    payload_a = bytearray(b"abcdefghijkl")
    payload_b = bytearray(b"abcdefghijkX")

    def make_component(buf):
        seen = []
        request = SimpleNamespace(ownership={"k": ((0, len(buf)),)})
        return SimpleNamespace(
            source_accessor=None,
            accessor=_ChunkedDigestAccessor(buf, seen),
            data_request=request,
        ), seen

    comp_a, seen_a = make_component(payload_a)
    comp_b, seen_b = make_component(payload_b)
    assert seen_a == [] and seen_b == []
    digest_a = access_checks.owned_digest(comp_a, "k")
    digest_b = access_checks.owned_digest(comp_b, "k")
    assert seen_a == [(0, 4), (4, 4), (8, 4)]
    assert digest_a != digest_b


@pytest.mark.parametrize("value", [0x0B, 0x16])
def test_owned_digest_rejects_missing_tile_result(value):
    from gdcp.adapters.access_checks import owned_digest

    class BrokenTile(_ChunkedDigestAccessor):
        def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
            return None

    component = SimpleNamespace(
        source_accessor=None,
        accessor=BrokenTile(bytearray([value, value]), []),
        data_request=SimpleNamespace(ownership={"k": [(0, 1), (1, 2)]}),
    )
    with pytest.raises(ValueError, match="not a Result"):
        owned_digest(component, "k")


@pytest.mark.parametrize("bad_payload", [False, 1])
def test_owned_digest_rejects_non_none_ok_tile_result(bad_payload):
    from gdcp.adapters.access_checks import owned_digest
    from gdtensor.builder import Ok

    class BadOkTile(_ChunkedDigestAccessor):
        def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
            return Ok(bad_payload)

    component = SimpleNamespace(
        source_accessor=None,
        accessor=BadOkTile(bytearray([0x0B, 0x0B]), []),
        data_request=SimpleNamespace(ownership={"k": [(0, 1), (1, 2)]}),
    )
    with pytest.raises(ValueError, match="expected Ok\\(None\\)"):
        owned_digest(component, "k")


def test_owned_digest_passes_writable_memoryview_to_tile_accessor():
    from hashlib import sha256
    from gdcp.adapters.access_checks import owned_digest
    from gdtensor.builder import Ok

    payload = bytes(range(16))
    seen_types = []

    class MemoryviewOnlyTile(_ChunkedDigestAccessor):
        def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
            seen_types.append(type(buffer))
            mv = buffer.cast("B")
            offsets = (base + idx * strides[0] for idx in range(counts[0]))
            mv[:] = b"".join(payload[off : off + width] for off in offsets)
            return Ok(None)

    component = SimpleNamespace(
        source_accessor=None,
        accessor=MemoryviewOnlyTile(payload, []),
        data_request=SimpleNamespace(
            ownership={"k": [(0, 4), (4, 8), (8, 12), (12, 16)]}
        ),
    )
    assert owned_digest(component, "k") == sha256(payload).digest()
    assert seen_types == [memoryview]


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
                {"dense": (f"dp-{rank // 2}", "cpu")},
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


class _FlakyVoteCoordinator:
    def __init__(self, rank, base, failed):
        self.rank = rank
        self.base = base
        self.failed = failed

    def wait(self) -> None:
        self.base.wait()

    def vote(self, ok):
        if self.rank == 0 and not self.failed[0]:
            self.failed[0] = True
            raise MemoryError("injected vote tensor OOM")
        return self.base.vote(ok)


def _drain_or_abort(acc):
    try:
        acc._gdcp_drain()
    except BaseException:
        acc._gdcp_abort()
        raise


def test_replicated_verify_vote_allocation_failure_does_not_strand_peer():
    pytest.importorskip("torch")
    from concurrent.futures import ThreadPoolExecutor

    from gdcp.adapters import _megatron_optimizer as adapter
    from gdcp.state import RankContext
    from gdtensor_conn.coord import ThreadCoordinator

    base = ThreadCoordinator(2, timeout=5)
    failed = [False]

    def run(rank):
        opt = SimpleNamespace(
            ctx=RankContext(rank, 2, _FlakyVoteCoordinator(rank, base, failed)),
            has_aliased=True,
            legacy_order=lambda *_a: False,
        )
        req = SimpleNamespace(mode="load")
        acc = adapter.ReplicatedMegatronOptimizerAccessor(
            opt, {}, req, global_fields={}
        )
        acc._gdcp_prepare_order([])
        acc._gdcp_arm()
        expected = MemoryError if rank == 0 else RuntimeError
        with pytest.raises(expected):
            _drain_or_abort(acc)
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


def test_megatron_rejects_active_te_extra_on_noop_shim_and_bad_pickle(tmp_path):
    import base64
    import pickle

    torch = pytest.importorskip("torch")
    from gdcp.adapters.megatron import MegatronAdapter, _validate_te_extra_payload
    from gdcp.state import RankContext

    # Astra P0-3: Megatron's non-TE ColumnParallelLinear no-op setter must not
    # silently swallow active FP8 _extra_state.
    class FakeShim(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, 2))

        def get_extra_state(self):
            return None

        def set_extra_state(self, state):
            pass

    FakeShim.__module__ = "megatron.core.tensor_parallel.layers"

    class FakeTEMLP(torch.nn.Module):
        def __init__(self, payload):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, 2))
            self._payload = payload

        def get_extra_state(self):
            return self._payload

        def set_extra_state(self, state):
            self._payload = state

    FakeTEMLP.__module__ = "transformer_engine.pytorch.module.linear"

    valid_bytes = pickle.dumps(
        {"extra_fp8_variables": {"fp8_checkpoint": True}, "recipe": None}
    )
    source_mod = FakeTEMLP(torch.tensor(list(valid_bytes), dtype=torch.uint8))
    MegatronCheckpointer.save(tmp_path / "valid-te", {"model": source_mod})

    shim = FakeShim()
    before_shim = shim.weight.detach().clone()
    with pytest.raises(ValueError, match="no TransformerEngine _extra_state setter"):
        MegatronCheckpointer.load(tmp_path / "valid-te", {"model": shim})
    assert torch.equal(shim.weight, before_shim)

    # Astra P1-1: Malformed or disallowed pickle globals must fail in preflight
    # BEFORE any model weights are mutated. Also verify protocol-4 BINGET reuse
    # of module names across memoized non-string objects (e.g. OrderedDict + deque).
    from collections import OrderedDict, deque

    nested_valid = pickle.dumps(
        {
            "extra_fp8_variables": {"margin": 0},
            "first": OrderedDict(a=1),
            "second": deque([1, 2]),
        },
        protocol=4,
    )
    _validate_te_extra_payload("ok", "u8", valid_bytes)
    _validate_te_extra_payload("ok-proto4", "u8", nested_valid)
    with pytest.raises(ValueError, match="malformed|truncated"):
        _validate_te_extra_payload("bad", "u8", b"\x80\x04not-a-pickle")
    evil = pickle.dumps((len, ("hello",)))
    with pytest.raises(ValueError, match="disallowed"):
        _validate_te_extra_payload("evil", "u8", evil)

    target_mod = FakeTEMLP(torch.empty(0, dtype=torch.uint8))
    target_mod.weight.data.fill_(7.0)
    before = target_mod.weight.detach().clone()
    ctx = RankContext(0, 1)
    adapter = MegatronAdapter(loading=True)
    adapter.describe({"model": target_mod}, ctx)
    bad_objects = {
        "model": {
            "_gdcp_megatron_model": 1,
            "aliases": {},
            "te_extra_state": {
                "_extra_state": {
                    "mode": "replicated",
                    "domain": "dense",
                    "fmt": "u8",
                    "b64": base64.b64encode(evil).decode("ascii"),
                }
            },
        }
    }
    with pytest.raises(ValueError, match="disallowed"):
        adapter.prepare_restore({"model": target_mod}, bad_objects)
    assert torch.equal(target_mod.weight, before)
    assert target_mod._payload.numel() == 0


def test_megatron_rejects_grouped_extra_without_merge_hook():
    torch = pytest.importorskip("torch")
    from gdcp.adapters.megatron import (
        _apply_grouped_extra,
        _supports_active_extra_state,
    )

    class NoHookGrouped(torch.nn.Module):
        def get_extra_state(self):
            return torch.empty(0, dtype=torch.uint8)

        def set_extra_state(self, state):
            self.extra = state

    mod = NoHookGrouped()
    assert not _supports_active_extra_state(mod, grouped=True)
    with pytest.raises(ValueError, match="did not consume extra state keys"):
        _apply_grouped_extra(
            mod,
            "fc1",
            {
                "_extra_state": torch.tensor([1, 2], dtype=torch.uint8),
                "_extra_state1": torch.tensor([3, 4], dtype=torch.uint8),
            },
        )


def test_megatron_te_clock_rejects_active_none_vs_step_and_packs_windows(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter
    from tests.gdcp.megatron_worker import FusedAdam

    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch.optimizers",
        SimpleNamespace(FusedAdam=FusedAdam),
    )

    # Astra P1-2: two active groups with step=None vs step=5 must be rejected
    # on save (under distributed/chained contract) and on load.
    p1 = torch.nn.Parameter(torch.ones(2, 2))
    p2 = torch.nn.Parameter(torch.ones(2, 2))
    inner = FusedAdam([{"params": [p1], "lr": 1e-3}, {"params": [p2], "lr": 2e-3}])
    inner.param_groups[1]["step"] = 5
    report = adapter.OptimizerReport(
        shards={},
        groups=[[{"lr": 1e-3}, {"lr": 2e-3}]],
        scalers=[None],
        classes=["TEFusedAdamW"],
        domains={},
        transport_ids={},
        child_domains=["dense"],
        distributed=True,
        instances=1,
        encodings=[
            {
                "master_weights": False,
                "store_param_remainders": False,
                "exp_avg_dtype": "F32",
                "exp_avg_sq_dtype": "F32",
            }
        ],
        group_clocks=[[(True, None), (True, 5)]],
        chained=False,
    )
    with pytest.raises(ValueError, match="inconsistent group clocks"):
        adapter._agree_group_clocks([report], {0: report})

    # Globally empty group (has_params=False) alongside stepped active group passes.
    empty_ok = adapter.OptimizerReport(
        shards={},
        groups=[[{"lr": 1e-3}, {"lr": 2e-3}]],
        scalers=[None],
        classes=["TEFusedAdamW"],
        domains={},
        transport_ids={},
        child_domains=["dense"],
        distributed=True,
        instances=1,
        encodings=report.encodings,
        group_clocks=[[(False, None), (True, 5)]],
        chained=True,
    )
    assert adapter._agree_group_clocks([empty_ok], {0: empty_ok}) == {
        (0, 0): None,
        (0, 1): 5,
    }

    # Opus P1-1: mixed BF16 + I16 fields pack by dtype instead of fragmenting per param.
    fields = {}
    for i in range(60):
        name = f"layer.{i}.weight"
        for field_name, dtype in (
            ("exp_avg", torch.bfloat16),
            ("exp_avg_sq", torch.bfloat16),
            ("main_param_remainder", torch.int16),
        ):
            key = f"state.{name}.{field_name}"
            fields[key] = adapter.OptimizerField(
                name, field_name, 1024, 1024, 1024, "dense", ((0, -1),), dtype
            )
    sorted_fields = dict(
        sorted(
            fields.items(),
            key=lambda e: (
                2,
                e[1].domain,
                e[1].owner_key,
                adapter.runtime._DTYPES[e[1].dtype],
                e[1].name,
                e[1].field,
            ),
        )
    )
    windows, _, _ = adapter._window_plan(
        list(sorted_fields),
        sorted_fields,
        lambda _f: (),
        adapter._WINDOW_BUDGET,
        adapter._WINDOW_BUDGET,
    )
    assert len(windows) == 2


def test_megatron_te_group_options_reject_torch_only_keys(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from tests.gdcp.megatron_worker import FusedAdam

    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch.optimizers",
        SimpleNamespace(FusedAdam=FusedAdam),
    )
    model = torch.nn.Linear(2, 2)
    inner = FusedAdam(model.parameters())
    inner.param_groups[0]["foreach"] = True
    with pytest.raises(NotImplementedError, match="foreach"):
        MegatronCheckpointer.save(
            tmp_path, {"model": model, "optimizer": SimpleNamespace(optimizer=inner)}
        )


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.0, "1"])
def test_megatron_unpadded_vocab_size_validation(tmp_path, value):
    with pytest.raises(ValueError, match="positive integer"):
        MegatronCheckpointer.save(tmp_path, {}, unpadded_vocab_size=value)
    with pytest.raises(ValueError, match="positive integer"):
        MegatronCheckpointer.load(tmp_path, {}, unpadded_vocab_size=value)


def _vocab_unit_model(torch, *, rows=6, foreign=False):
    from tests.gdcp.megatron_worker import VocabParallelEmbedding

    nn = torch.nn
    model = nn.Module()
    model.embedding = nn.Module()
    module = VocabParallelEmbedding(
        nn.Parameter(torch.arange(rows * 2.0).view(rows, 2))
    )
    model.embedding.add_module("foreign" if foreign else "word_embeddings", module)
    model.embedding.position_embeddings = nn.Embedding(3, 2)
    model.embedding.position_embeddings.weight.is_embedding_or_output_parameter = True
    return model


@pytest.mark.parametrize("fmt", ["safetensors", "dcp", "hf"])
@pytest.mark.parametrize("rows", [2, 6])
def test_megatron_vocab_schema_modes(tmp_path, fmt, rows):
    torch = pytest.importorskip("torch")
    from gdcp.adapters.megatron import MegatronAdapter
    from gdcp.state import RankContext

    dtype = torch.float32
    source = _vocab_unit_model(torch)
    target = _vocab_unit_model(torch)
    key = "embedding.word_embeddings.weight"
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    state = {"model": source, "extra_state": {"step": 4}}
    v1_component = MegatronAdapter().describe(state, RankContext(0, 1)).components[0]
    assert v1_component.objects == {"aliases": {}, "_gdcp_megatron_model": 1}
    assert key in v1_component.shape_hints
    v2_component = (
        MegatronAdapter(unpadded_vocab_size=rows)
        .describe(state, RankContext(0, 1))
        .components[0]
    )
    assert v2_component.objects == {
        "aliases": {},
        "_gdcp_megatron_model": 2,
        "vocab": {"unpadded_vocab_size": rows, "keys": [key]},
    }
    assert key not in v2_component.shape_hints
    if rows == 6:
        assert v2_component.data_request is not None
        assert (
            v2_component.data_request.tensors[key].data_ptr()
            == source.get_parameter(key).data_ptr()
        )

    MegatronCheckpointer.save(v1, state, checkpoint_format=fmt)
    MegatronCheckpointer.save(
        v2, state, checkpoint_format=fmt, unpadded_vocab_size=rows
    )
    target_state = {"model": target, "extra_state": None}
    MegatronCheckpointer.load(v1, target_state)
    torch.testing.assert_close(source.state_dict(), target.state_dict())
    unchanged = {key: value.clone() for key, value in target.state_dict().items()}
    for path, requested, message in (
        (v1, rows, "saved without unpadded_vocab_size"),
        (v2, None, f"saved with unpadded_vocab_size={rows}"),
        (v2, rows - 1, f"saved with unpadded_vocab_size={rows}"),
    ):
        with pytest.raises(ValueError, match=message):
            MegatronCheckpointer.load(path, target_state, unpadded_vocab_size=requested)
        torch.testing.assert_close(unchanged, target.state_dict())

    MegatronCheckpointer.load(v2, target_state, unpadded_vocab_size=rows)
    assert torch.equal(
        target.get_parameter(key)[:rows], source.get_parameter(key)[:rows]
    )
    assert torch.equal(
        target.get_parameter(key)[rows:], torch.zeros((6 - rows, 2), dtype=dtype)
    )
    assert torch.equal(
        target.embedding.position_embeddings.weight,
        source.embedding.position_embeddings.weight,
    )
    state = {}
    MegatronCheckpointer.load(v2, state, load_common_state_only=True)
    assert state == {"extra_state": {"step": 4}}
    with pytest.raises(ValueError, match="load_common_state_only=True"):
        MegatronCheckpointer.load(
            v2, {}, load_common_state_only=True, unpadded_vocab_size=rows
        )


def test_megatron_vocab_inventory_rejections(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp import FSDP2Checkpointer

    with pytest.raises(NotImplementedError, match="unpadded_vocab_size"):
        FSDP2Checkpointer.save(tmp_path, {}, unpadded_vocab_size=1)
    with pytest.raises(NotImplementedError, match="unpadded_vocab_size"):
        FSDP2Checkpointer.load(tmp_path, {}, unpadded_vocab_size=1)
    for model, rows, error, message in (
        (torch.nn.Linear(2, 2), 2, ValueError, "requires at least one vocabulary"),
        (_vocab_unit_model(torch), 7, ValueError, "exceeds padded vocabulary size"),
        (
            _vocab_unit_model(torch, foreign=True),
            2,
            NotImplementedError,
            "VocabParallelEmbedding slot",
        ),
    ):
        with pytest.raises(error, match=message):
            MegatronCheckpointer.save(
                tmp_path, {"model": model}, unpadded_vocab_size=rows
            )
    model = _vocab_unit_model(torch)
    model.output_layer = torch.nn.Linear(2, 5)
    with pytest.raises(ValueError, match="disagree on padded vocabulary size"):
        MegatronCheckpointer.save(tmp_path, {"model": model}, unpadded_vocab_size=2)
    # Astra P2-1: An out-of-allowlist VocabParallelEmbedding sharing the
    # word_embeddings parameter must still be rejected regardless of order.
    from tests.gdcp.megatron_worker import VocabParallelEmbedding

    aliased_foreign = _vocab_unit_model(torch)
    aliased_foreign.embedding.foreign = VocabParallelEmbedding(
        aliased_foreign.embedding.word_embeddings.weight
    )
    with pytest.raises(NotImplementedError, match="VocabParallelEmbedding slot"):
        MegatronCheckpointer.save(
            tmp_path, {"model": aliased_foreign}, unpadded_vocab_size=2
        )


def test_megatron_vocab_frozen_word_emb_fp32_alias_atomicity_and_spool(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    spool = tmp_path / "custom-spool"
    spool.mkdir()
    monkeypatch.setenv("GDCP_MEGATRON_SPOOL_DIR", str(spool))

    # Astra P1-1 + Opus P1-1: Frozen word embedding + FP32 optimizer over
    # position_embeddings must keep ALL live weights & optimizer state intact
    # when the non-vocab FP32 main_param is corrupted, across all 3 formats.
    for fmt in ("safetensors", "dcp", "hf"):
        source = _vocab_unit_model(torch)
        source.embedding.word_embeddings.weight.requires_grad_(False)
        source.embedding.word_embeddings.weight.data.fill_(3.0)
        source.embedding.position_embeddings.weight.data.fill_(5.0)
        opt = torch.optim.AdamW([source.embedding.position_embeddings.weight], lr=1e-3)
        opt.state[source.embedding.position_embeddings.weight] = {
            "step": torch.tensor(2.0),
            "exp_avg": torch.full_like(
                source.embedding.position_embeddings.weight, 0.25
            ),
            "exp_avg_sq": torch.full_like(
                source.embedding.position_embeddings.weight, 0.5
            ),
        }
        path = tmp_path / f"frozen-{fmt}"
        MegatronCheckpointer.save(
            path,
            {"model": source, "optimizer": SimpleNamespace(optimizer=opt)},
            checkpoint_format=fmt,
            unpadded_vocab_size=4,
        )
        # First verify healthy load succeeds cleanly in all 3 formats.
        healthy = _vocab_unit_model(torch)
        healthy.embedding.word_embeddings.weight.requires_grad_(False)
        healthy.embedding.word_embeddings.weight.data.fill_(11.0)
        healthy.embedding.position_embeddings.weight.data.fill_(17.0)
        healthy_opt = torch.optim.AdamW(
            [healthy.embedding.position_embeddings.weight], lr=1e-2
        )
        MegatronCheckpointer.load(
            path,
            {"model": healthy, "optimizer": SimpleNamespace(optimizer=healthy_opt)},
            unpadded_vocab_size=4,
        )
        assert torch.equal(
            healthy.embedding.word_embeddings.weight[:4],
            torch.full((4, 2), 3.0),
        )
        assert torch.equal(
            healthy.embedding.word_embeddings.weight[4:],
            torch.zeros((2, 2)),
        )
        assert torch.equal(
            healthy.embedding.position_embeddings.weight,
            torch.full((3, 2), 5.0),
        )

        # Corrupt saved non-vocab main_param bytes in-place (preserving exact
        # file size and headers) across all 3 formats.
        import struct

        old_bytes = struct.pack("<f", 5.0)
        new_bytes = struct.pack("<f", 99.0)
        if fmt == "hf":
            file_path = path / "model.safetensors"
            tensors = load_file(file_path)
            tensors[
                "optimizer.state.embedding.position_embeddings.weight.main_param"
            ] = torch.full_like(
                tensors[
                    "optimizer.state.embedding.position_embeddings.weight.main_param"
                ],
                99.0,
            )
            save_file(tensors, file_path)
        elif fmt == "safetensors":
            opt_file = next((path / "optimizer").glob("*.safetensors"))
            raw = opt_file.read_bytes()
            assert old_bytes in raw
            opt_file.write_bytes(raw.replace(old_bytes, new_bytes, 1))
        else:
            opt_file = next((path / "optimizer").glob("*.distcp"))
            raw = opt_file.read_bytes()
            assert old_bytes in raw
            opt_file.write_bytes(raw.replace(old_bytes, new_bytes, 1))

        target = _vocab_unit_model(torch)
        target.embedding.word_embeddings.weight.requires_grad_(False)
        target.embedding.word_embeddings.weight.data.fill_(11.0)
        target.embedding.position_embeddings.weight.data.fill_(17.0)
        target_opt = torch.optim.AdamW(
            [target.embedding.position_embeddings.weight], lr=1e-2
        )
        with pytest.raises(ValueError, match="FP32 model and optimizer main_param"):
            MegatronCheckpointer.load(
                path,
                {"model": target, "optimizer": SimpleNamespace(optimizer=target_opt)},
                unpadded_vocab_size=4,
            )
        assert torch.equal(
            target.embedding.word_embeddings.weight,
            torch.full_like(target.embedding.word_embeddings.weight, 11.0),
        )
        assert torch.equal(
            target.embedding.position_embeddings.weight,
            torch.full_like(target.embedding.position_embeddings.weight, 17.0),
        )
        assert not target_opt.state
        assert target_opt.param_groups[0]["lr"] == 1e-2


def test_megatron_vocab_permuted_physical_shards():
    torch = pytest.importorskip("torch")
    from gdcp.adapters import _megatron_optimizer as adapter
    from gdcp.adapters.megatron import TensorSpec, Topology
    from gdtensor.builder import Shard

    # Astra P1-2 + Opus P1-2: Physical optimizer shards in permuted DP-rank
    # order ([2, 4) on dp=0 and [0, 2) on dp=1) must sort before sweeping.
    state = object.__new__(adapter.OptimizerState)
    state.specs = {
        "embedding.word_embeddings.weight": TensorSpec(
            (4, 1), torch.float32, [4, 1], Shard(0), True, "dense", vocab_padded_rows=4
        )
    }
    state.topology = Topology(
        (0,), (0,), (0,), (0, 1), (0, 1), None, 0, (0,), (0,), (0, 1)
    )
    state.instances = 1
    state.distributed = True
    state.owners = {"embedding.word_embeddings.weight": (0,)}
    state.owner_aliases = {(0,): set()}
    state.vocab_records = {
        (0, 0, 0): (
            0,
            {
                "embedding.word_embeddings.weight": adapter.ShardRecord(
                    0, 0, 2, 4, {"main_param": torch.float32}, None, False
                )
            },
        ),
        (0, 0, 1): (
            1,
            {
                "embedding.word_embeddings.weight": adapter.ShardRecord(
                    0, 0, 0, 2, {"main_param": torch.float32}, None, False
                )
            },
        ),
    }
    field = adapter.OptimizerField(
        "embedding.word_embeddings.weight",
        "main_param",
        2,
        2,
        4,
        "dense",
        ((0, -1),),
        torch.float32,
        "vocab",
    )
    for loading in (False, True):
        transfers = list(
            state._vocab_optimizer_transfers(
                "state.embedding.word_embeddings.weight.main_param", field, loading
            )
        )
        assert sum(item.count for item in transfers) == 4
        if not loading:
            assert {(t.sender, t.receiver, t.count) for t in transfers} == {
                (1, 0, 2),
                (0, 1, 2),
            }
        else:
            assert {(t.sender, t.receiver, t.count) for t in transfers} == {
                (0, 1, 2),
                (1, 0, 2),
            }


def _check_vocab_interval_case(random, physical_fn, vocab_fn, transfer_fn):
    rows, tp, dp, width = (random.randint(1, limit) for limit in (50, 8, 8, 6))
    padded = -(-rows // tp) + random.randint(0, 12)
    physical, canonical = [], []
    for t in range(tp):
        count = padded * width
        cuts = [0, *sorted(random.randint(0, count) for _ in range(dp - 1)), count]
        for d, (start, end) in enumerate(zip(cuts, cuts[1:])):
            rank = t * dp + d
            physical.append((rank, *physical_fn(rows, width, padded, t, start, end)))
            canonical.append((rank, *vocab_fn(rows, width, tp, t, dp, d)))
    for loading in (False, True):
        transfers = list(transfer_fn("weight", physical, canonical, loading=loading))
        source, target = (canonical, physical) if loading else (physical, canonical)
        received: list[list[int]] = [[] for _ in target]
        assert sum(item.count for item in transfers) == rows * width
        for item in transfers:
            _, s, e = source[item.sender]
            _, a, b = target[item.receiver]
            start = s + item.input_offset
            assert start == a + item.output_offset
            assert start + item.count <= min(e, b)
            received[item.receiver].extend(range(start, start + item.count))
        assert received == [list(range(a, b)) for _, a, b in target]


def test_megatron_vocab_interval_sweep():
    pytest.importorskip("torch")
    from random import Random

    from gdcp.adapters._megatron_optimizer import (
        _physical_vocab_interval,
        _vocab_interval,
        _vocab_transfers,
    )

    random = Random(68191)
    for _ in range(250):
        _check_vocab_interval_case(
            random, _physical_vocab_interval, _vocab_interval, _vocab_transfers
        )


@pytest.mark.parametrize("mode", ["layouts", "optimizers", "faults"])
def test_megatron_phase4b_gloo(tmp_path, mode):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Vocabulary padding resharding requires Gloo")
    from tests.gdcp.megatron_worker import phase4b_gloo_worker

    _spawn_gloo(torch, phase4b_gloo_worker, tmp_path, mode, 4)


@pytest.mark.parametrize("case", ["local-tied", "fp32-untied", "te-tied", "te-untied"])
@pytest.mark.cuda
def test_real_megatron_vocab_4gpu(tmp_path, case):
    torch = pytest.importorskip("torch")
    if os.environ.get("GDCP_RUN_MEGATRON_TESTS") != "1":
        pytest.skip(
            "set GDCP_RUN_MEGATRON_TESTS=1 to run the Megatron vocabulary matrix"
        )
    if torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available():
        pytest.skip(
            "Megatron vocabulary checkpointing requires four CUDA devices with NCCL"
        )
    if case.startswith("te-"):
        pytest.importorskip("transformer_engine.pytorch", exc_type=ImportError)
    pytest.importorskip("megatron.core")
    _run_worker(tmp_path, f"real-vocab:{case}", timeout=480)


def test_megatron_rejects_packed_ssm_and_fused_mla(tmp_path):
    torch = pytest.importorskip("torch")

    # P0-1a: Parameter with partition_sizes (Mamba/GatedDeltaNet/Hybrid)
    packed_model = torch.nn.Linear(4, 4, bias=False)
    packed_model.weight.tensor_model_parallel = True
    packed_model.weight.partition_dim = 0
    packed_model.weight.partition_sizes = [2, 2]
    with pytest.raises(NotImplementedError, match="partition_sizes"):
        MegatronCheckpointer.save(tmp_path / "packed", {"model": packed_model})

    # P0-1b: Unsupported packed module classes (MambaMixer, GatedDeltaNet)
    for cls_name in ("MambaMixer", "GatedDeltaNet", "GatedDeltaProduct"):
        mod_cls = type(cls_name, (torch.nn.Module,), {})
        wrapper = torch.nn.Module()
        setattr(wrapper, "mixer", mod_cls())
        wrapper.weight = torch.nn.Parameter(torch.ones(2, 2))
        with pytest.raises(NotImplementedError, match=cls_name):
            MegatronCheckpointer.save(tmp_path / cls_name, {"model": wrapper})

    # P0-1c: Module with in_proj_split_sections
    split_mod = torch.nn.Linear(4, 4, bias=False)
    split_mod.in_proj_split_sections = [2, 2]
    with pytest.raises(NotImplementedError, match="split-section"):
        MegatronCheckpointer.save(tmp_path / "split", {"model": split_mod})

    # P0-1d: Fused MLA linear_qkv_down_proj
    mla_mod = torch.nn.Module()
    mla_mod.linear_qkv_down_proj = torch.nn.Linear(4, 4, bias=False)
    with pytest.raises(NotImplementedError, match="linear_qkv_down_proj"):
        MegatronCheckpointer.save(tmp_path / "mla", {"model": mla_mod})


def _pickle_global_call(module_name: str, attr_name: str) -> bytes:
    import pickle

    class _BadReduce:
        def __reduce__(self):
            return (
                getattr(__import__(module_name, fromlist=[attr_name]), attr_name),
                (),
            )

    return pickle.dumps(_BadReduce(), protocol=4)


def _zip_with_extra_pkl(good_pkl: bytes, extra_pkl: bytes) -> bytes:
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", good_pkl)
        zf.writestr("archive/evil.pkl", extra_pkl)
    return buf.getvalue()


def _nested_storage_exploit(torch) -> bytes:
    import pickle

    class _InnerEvil:
        def __reduce__(self):
            return (len, ("nested",))

    inner = pickle.dumps(_InnerEvil(), protocol=4)

    class _OuterStorage:
        def __reduce__(self):
            return (torch.storage._load_from_bytes, (inner,))

    return pickle.dumps(_OuterStorage(), protocol=4)


def test_megatron_te_extra_state_exact_allowlist_and_zip_guard(tmp_path):
    torch = pytest.importorskip("torch")
    import pickle
    from gdcp.adapters import megatron

    # P0-2a: Prefix bypasses (torch.hub.load, numpy.testing._private.utils.runstring)
    for mod_name, attr_name in (
        ("torch.hub", "load"),
        ("numpy.testing._private.utils", "runstring"),
    ):
        raw = _pickle_global_call(mod_name, attr_name)
        with pytest.raises(
            ValueError, match="disallowed TransformerEngine _extra_state global"
        ):
            megatron._validate_te_extra_payload("layer._extra_state", "u8", raw)

    # P0-2b: Trailing bytes after pickle STOP opcode
    valid_raw = pickle.dumps({"extra_fp8_variables": {}}, protocol=4)
    with pytest.raises(ValueError, match="truncated or trailing"):
        megatron._validate_te_extra_payload(
            "layer._extra_state", "u8", valid_raw + b"junk"
        )

    # P0-2c: Malicious nested pickle inside torch.storage._load_from_bytes
    with pytest.raises(
        ValueError, match="failed to decode|WeightsUnpickler|Unsupported global"
    ):
        megatron._validate_te_extra_payload(
            "layer._extra_state", "u8", _nested_storage_exploit(torch)
        )

    # P0-2d: Malicious secondary .pkl entry inside bytesio ZIP archive fails before weight mutation
    evil_zip = _zip_with_extra_pkl(valid_raw, _pickle_global_call("torch.hub", "load"))
    with pytest.raises(
        ValueError, match="disallowed TransformerEngine _extra_state global"
    ):
        megatron._validate_te_extra_payload("layer._extra_state", "bytesio", evil_zip)

    class _BytesIOExtraLinear(torch.nn.Module):
        def __init__(self, fill: float):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), fill))
            self.extra = io.BytesIO(valid_raw)

        def get_extra_state(self):
            return io.BytesIO(self.extra.getvalue())

        def set_extra_state(self, state):
            self.extra = io.BytesIO(state.getvalue())

    _BytesIOExtraLinear.__module__ = "transformer_engine.pytorch.module.linear"
    src = _BytesIOExtraLinear(5.0)
    path = tmp_path / "te-zip-ckpt"
    MegatronCheckpointer.save(path, {"model": src}, checkpoint_format="safetensors")
    import base64

    _mutate_root_component_objects(
        path,
        "model",
        lambda objs: objs[megatron._TE_EXTRA]["_extra_state"].__setitem__(
            "b64", base64.b64encode(evil_zip).decode("ascii")
        ),
    )

    dst = _BytesIOExtraLinear(17.0)
    with pytest.raises(
        ValueError, match="disallowed TransformerEngine _extra_state global"
    ):
        MegatronCheckpointer.load(path, {"model": dst})
    assert torch.equal(dst.weight, torch.full((2, 2), 17.0))


def _mutate_root_component_objects(path: Path, component: str, mutate) -> None:
    from gdcp import desc

    obj_path = path / desc.OBJECTS_NAME
    doc = desc.read_checkpoint_objects(obj_path)
    mutate(doc["components"][component])
    doc["components"] = {
        name: desc._encode_object(value) for name, value in doc["components"].items()
    }
    desc.atomic_write(obj_path, desc.json_bytes(doc))


def _write_root_component_objects(
    path: Path, clean_doc: dict, component: str, mutate
) -> None:
    from copy import deepcopy
    from gdcp import desc

    doc = deepcopy(clean_doc)
    mutate(doc["components"][component])
    doc["components"] = {
        name: desc._encode_object(value) for name, value in doc["components"].items()
    }
    desc.atomic_write(path / desc.OBJECTS_NAME, desc.json_bytes(doc))


def test_megatron_te_semantic_hash_framing():
    pytest.importorskip("torch")
    from hashlib import sha256
    from gdcp.adapters import megatron

    def digest_of(value):
        h = sha256()
        megatron._hash_te_value(h, value)
        return h.digest()

    # P1-2: Container boundaries and key types must never collide.
    assert digest_of([[1], 2]) != digest_of([[1, 2]])
    assert digest_of(["a", "bc"]) != digest_of(["ab", "c"])
    assert digest_of({1: "a"}) != digest_of({"1": "a"})
    assert digest_of((1, 2)) != digest_of([1, 2])


class _FakeDelayedScaling:
    def __init__(self, amax_history_len: int):
        self.amax_history_len = amax_history_len


_FakeDelayedScaling.__name__ = "DelayedScaling"


def test_megatron_te_extra_state_preflight_structure_and_grouped(tmp_path):
    torch = pytest.importorskip("torch")
    import base64
    import pickle
    from gdcp.adapters import megatron

    # P1-3a: Non-dict and missing extra_fp8_variables fail validation
    for bad in (42, {}, {"extra_fp8_variables": "not-a-dict"}):
        raw = pickle.dumps(bad, protocol=4)
        with pytest.raises(
            ValueError, match="malformed TransformerEngine _extra_state"
        ):
            megatron._validate_te_extra_payload("layer._extra_state", "u8", raw)

    # P1-3b: DelayedScaling missing required tensors or bad history length
    recipe = _FakeDelayedScaling(4)
    with pytest.raises(ValueError, match="missing or empty"):
        megatron._validate_te_decoded_state(
            "layer._extra_state", {"extra_fp8_variables": {}, "recipe": recipe}
        )
    bad_hist = {
        "extra_fp8_variables": {},
        "recipe": recipe,
        "scale_fwd": torch.ones(1),
        "amax_history_fwd": torch.ones(3),
        "scale_bwd": torch.ones(1),
        "amax_history_bwd": torch.ones(4),
    }
    with pytest.raises(ValueError, match="history shape disagrees"):
        megatron._validate_te_decoded_state("layer._extra_state", bad_hist)

    # P1-3c: TEGroupedLinear incompatible slot shapes fail validation
    slot_a = {
        "extra_fp8_variables": {},
        "recipe": _FakeDelayedScaling(2),
        "scale_fwd": torch.ones(1),
        "amax_history_fwd": torch.ones(2),
        "scale_bwd": torch.ones(1),
        "amax_history_bwd": torch.ones(2),
    }
    slot_b = {**slot_a, "amax_history_fwd": torch.ones(4)}
    with pytest.raises(ValueError, match="inconsistent TEGroupedLinear"):
        megatron._validate_grouped_te_decoded(
            "experts.linear_fc1", torch.nn.Module(), [slot_a, slot_b]
        )

    # P1-3d: End-to-end load aborts BEFORE mutating live weights when saved extra_state is invalid
    class _U8ExtraLinear(torch.nn.Module):
        def __init__(self, fill: float):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), fill))
            self.extra = torch.tensor(
                list(pickle.dumps({"extra_fp8_variables": {}}, protocol=4)),
                dtype=torch.uint8,
            )

        def get_extra_state(self):
            return self.extra.clone()

        def set_extra_state(self, state):
            self.extra = state.clone()

    _U8ExtraLinear.__module__ = "transformer_engine.pytorch.module.linear"
    path = tmp_path / "te-bad-struct"
    MegatronCheckpointer.save(
        path, {"model": _U8ExtraLinear(5.0)}, checkpoint_format="safetensors"
    )
    bad_raw = pickle.dumps(42, protocol=4)
    _mutate_root_component_objects(
        path,
        "model",
        lambda objs: objs[megatron._TE_EXTRA]["_extra_state"].__setitem__(
            "b64", base64.b64encode(bad_raw).decode("ascii")
        ),
    )

    dst = _U8ExtraLinear(17.0)
    with pytest.raises(ValueError, match="malformed TransformerEngine _extra_state"):
        MegatronCheckpointer.load(path, {"model": dst})
    assert torch.equal(dst.weight, torch.full((2, 2), 17.0))


class _TestGradScaler:
    def __init__(self, torch):
        self.scale = torch.tensor([64.0])
        self.growth_tracker = 1

    def state_dict(self):
        return {"scale": self.scale, "growth_tracker": self.growth_tracker}

    def load_state_dict(self, state):
        self.scale = state["scale"]
        self.growth_tracker = state["growth_tracker"]


def _make_simple_opt_state(torch, fill: float, *, with_scaler=False, extra_group=None):
    dtype = torch.bfloat16 if with_scaler else torch.float32
    model = torch.nn.Linear(4, 4, bias=False).to(dtype=dtype)
    model.weight.data.fill_(fill)
    opt_param = (
        torch.nn.Parameter(model.weight.detach().float().clone())
        if with_scaler
        else model.weight
    )
    group = {"params": [opt_param], "lr": 1e-3}
    if extra_group:
        group.update(extra_group)
    opt = torch.optim.AdamW([group])
    opt.state[opt_param] = {
        "step": torch.tensor(2.0),
        "exp_avg": torch.full_like(opt_param, 0.25),
        "exp_avg_sq": torch.full_like(opt_param, 0.5),
    }
    if with_scaler:
        wrapper = SimpleNamespace(
            optimizer=opt,
            grad_scaler=_TestGradScaler(torch),
            float16_groups=[[model.weight]],
            fp32_from_float16_groups=[[opt_param]],
            fp32_from_fp32_groups=[[]],
        )
    else:
        wrapper = SimpleNamespace(optimizer=opt)
    return {"model": model, "optimizer": wrapper}


def test_megatron_optimizer_preflight_validation_and_scheduler_keys(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp import desc

    # P1-5: Megatron ParamGroupOverride scheduler keys round-trip cleanly
    sched_keys = {"start_wd": 0.1, "end_wd": 0.01, "optimizer": "adam"}
    src = _make_simple_opt_state(torch, 5.0, with_scaler=True, extra_group=sched_keys)
    path = tmp_path / "opt-sched"
    MegatronCheckpointer.save(path, src, checkpoint_format="safetensors")

    dst = _make_simple_opt_state(
        torch,
        17.0,
        with_scaler=True,
        extra_group={"start_wd": 0.0, "end_wd": 0.0, "optimizer": "other"},
    )
    MegatronCheckpointer.load(path, dst)
    loaded_group = dst["optimizer"].optimizer.param_groups[0]
    assert loaded_group["start_wd"] == 0.1
    assert loaded_group["end_wd"] == 0.01
    assert loaded_group["optimizer"] == "adam"

    # P1-4: Corrupting group options or grad_scaler values fails BEFORE mutating live weights/optimizer
    clean_doc = desc.read_checkpoint_objects(path / desc.OBJECTS_NAME)
    mutations = [
        (
            "lr-str",
            lambda d: d["param_groups"][0].__setitem__("lr", "bad"),
            "invalid Megatron optimizer group option lr",
        ),
        (
            "betas-range",
            lambda d: d["param_groups"][0].__setitem__("betas", [1.5, 0.9]),
            "invalid Megatron optimizer group option betas",
        ),
        (
            "betas-len",
            lambda d: d["param_groups"][0].__setitem__("betas", []),
            "invalid Megatron optimizer group option betas",
        ),
        (
            "lr-missing",
            lambda d: d["param_groups"][0].pop("lr"),
            "missing required option lr",
        ),
        (
            "scaler-bad",
            lambda d: d["_gdcp_megatron_optimizer"]["grad_scalers"][0].__setitem__(
                "scale", "bad"
            ),
            "invalid grad scaler value",
        ),
    ]
    for _, mutate, pattern in mutations:
        _write_root_component_objects(path, clean_doc, "optimizer", mutate)
        target = _make_simple_opt_state(torch, 17.0, with_scaler=True)
        target["optimizer"].optimizer.state.clear()
        with pytest.raises(ValueError, match=pattern):
            MegatronCheckpointer.load(path, target)
        assert torch.equal(
            target["model"].weight, torch.full((4, 4), 17.0, dtype=torch.bfloat16)
        )
        assert not target["optimizer"].optimizer.state
        assert target["optimizer"].grad_scaler.scale.item() == 64.0


def _corrupt_rank1_opt_schedule(path_b: Path, fmt: str) -> None:
    import json
    from gdcp import desc, hf

    if fmt == "hf":
        obj_path = path_b / "optimizer.json"
        doc = desc.read_objects(obj_path)
        doc[hf._OPTIMIZER_TENSORS] = list(doc[hf._OPTIMIZER_TENSORS][1:])
        desc.write_objects(obj_path, doc)
        return
    manifest_path = path_b / desc.MANIFEST_NAME
    doc = json.loads(manifest_path.read_text())
    doc["storage_view"]["optimizer"]["d_tensor_table"]["named_d_tensors"].reverse()
    manifest_path.write_text(json.dumps(doc))


def _run_two_rank_schedule_load(
    tmp_path, monkeypatch, fmt, path_a, path_b, expect_fail
):
    torch = pytest.importorskip("torch")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, local
    from gdcp.adapters import _megatron_optimizer, megatron
    from gdcp.state import RankContext
    from gdtensor_conn.coord import ThreadCoordinator

    coord = ThreadCoordinator(2, timeout=5)
    current = local()
    dp_group = object()
    slots = [None, None]
    gate = Barrier(2)

    def thread_gather(ctx, value):
        slots[ctx.rank] = value
        gate.wait()
        out = list(slots)
        gate.wait()
        return out

    monkeypatch.setattr(megatron.dist, "get_process_group_ranks", lambda g: [0, 1])
    monkeypatch.setattr(megatron.dist, "get_world_size", lambda g: 2)
    monkeypatch.setattr(megatron, "gather", thread_gather)
    monkeypatch.setattr(
        _megatron_optimizer, "_gather_opt", thread_gather, raising=False
    )

    from contextlib import nullcontext

    def run(rank):
        current.value = RankContext(rank, 2, coord)
        target = _make_simple_opt_state(torch, 17.0)
        target["model"].pg_collection = SimpleNamespace(dp=dp_group)
        target["optimizer"].optimizer.state.clear()
        path = path_a if rank == 0 else path_b
        guard = (
            pytest.raises(RuntimeError, match="ranks disagree")
            if expect_fail
            else nullcontext()
        )
        with guard:
            megatron.load_checkpoint(
                path, target, context_fn=lambda process_group=None: current.value
            )
        expected = 17.0 if expect_fail else 5.0
        assert torch.equal(target["model"].weight, torch.full((4, 4), expected))
        assert coord.vote(True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))


@pytest.mark.parametrize("fmt", ["safetensors", "dcp", "hf"])
def test_megatron_load_cross_rank_optimizer_schedule_agreement(
    tmp_path, monkeypatch, fmt
):
    torch = pytest.importorskip("torch")
    import shutil

    src = _make_simple_opt_state(torch, 5.0)
    copy_a = tmp_path / f"copy-a-{fmt}"
    copy_b = tmp_path / f"copy-b-{fmt}"
    MegatronCheckpointer.save(copy_a, src, checkpoint_format=fmt)
    shutil.copytree(copy_a, copy_b)

    # P0-3a: Rank-local copies at different paths with identical logical schedule succeed.
    _run_two_rank_schedule_load(tmp_path, monkeypatch, fmt, copy_a, copy_b, False)

    # P0-3b: Divergent optimizer schedule on rank 1 fails collectively before mutating weights.
    _corrupt_rank1_opt_schedule(copy_b, fmt)
    _run_two_rank_schedule_load(tmp_path, monkeypatch, fmt, copy_a, copy_b, True)


def _deliver_chunks(buf, sizes, callback):
    from gdtensor.builder import Err, Ok

    for size in sizes:
        view = (ctypes.c_ubyte * size).from_buffer(buf, 0)
        res = callback(ctypes.addressof(view), size)
        if type(res) is Err:
            return res
    return Ok(None)


class _BadCountAccessor:
    def __init__(self, deliver_sizes):
        self.deliver_sizes = deliver_sizes
        self.buf = bytearray(b"abcdefgh")

    def read_to_buffer(self, rng, callback):
        return _deliver_chunks(self.buf, self.deliver_sizes, callback)


def test_owned_digest_rejects_short_and_over_read():
    from gdcp.adapters import access_checks

    # P2-1: Short read (2 of 4 bytes) and over-read (3+2 of 4 bytes) must fail.
    for sizes in ([2], [3, 2]):
        comp = SimpleNamespace(
            source_accessor=None,
            accessor=_BadCountAccessor(sizes),
            data_request=SimpleNamespace(ownership={"k": ((0, 4),)}),
        )
        with pytest.raises(ValueError, match="accessor delivered"):
            access_checks.owned_digest(comp, "k")


def test_core_save_failure_calls_only_gdcp_abort(monkeypatch):
    from gdcp import core
    from gdcp.state import RankContext
    from gdtensor.builder import CheckFailedError, Err

    calls = []

    class _UserAccessor:
        def abort(self):
            calls.append("abort")

        def _gdcp_abort(self):
            calls.append("_gdcp_abort")

    agreement = SimpleNamespace(ctx=RankContext(0, 1), observe=lambda: None)
    compute = SimpleNamespace(data_accessor=_UserAccessor())
    storage = SimpleNamespace(
        physical_layout=SimpleNamespace(
            tensor_entries=[object()], container_format="safetensors"
        )
    )
    failure = Err(CheckFailedError("disk", "boom"))
    monkeypatch.setattr(core, "_rank_save", lambda ctx, c, s, verify: failure)
    monkeypatch.setattr(core, "_raise_io_interrupt", lambda s: None)

    result = core._save_one(agreement, compute, storage)
    assert result is failure
    assert calls == ["_gdcp_abort"]


def _intercept_group(dist, name, wrapped, group, seen, public):
    original = getattr(dist, name)

    def call(*args, **kwargs):
        contains = any(x is wrapped for x in (*args, *kwargs.values()))
        if contains and not public:
            raise KeyError(wrapped)
        if contains:
            seen.add(name)
            args = tuple(group if x is wrapped else x for x in args)
            kwargs = {k: group if v is wrapped else v for k, v in kwargs.items()}
        return original(*args, **kwargs)

    return call


def test_reloadable_process_group_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.spawn(_reloadable_roundtrip, args=(tmp_path,), nprocs=2)


def _reloadable_roundtrip(rank, tmp_path):
    torch = pytest.importorskip("torch")
    from gdtensor_conn._torch_dist import dist
    from torch.distributed import HashStore, distributed_c10d as c10d
    from tests.gdcp.megatron_worker import _native_state, parallel_groups
    from gdcp.adapters import _megatron_optimizer, megatron  # import before patching

    class ReloadableProcessGroup(dist.ProcessGroup):
        def __init__(self, group):
            super().__init__(
                HashStore(), dist.get_rank(group), dist.get_world_size(group)
            )
            self.group = group

        @property
        def group_name(self):
            raise RuntimeError("ProcessGroup name not set")

    monkeypatch = pytest.MonkeyPatch()
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        groups = parallel_groups(1)
        source = _native_state(groups, wide=False)
        target = _native_state(groups, offset=40, lr=0.2, wide=False)
        wrapped = ReloadableProcessGroup(group)
        seen = set()

        for name in (
            "get_process_group_ranks",
            "get_rank",
            "get_backend",
            "get_world_size",
            "all_gather_object",
            "all_to_all_single",
            "all_gather",
            "all_reduce",
            "barrier",
        ):
            private, public = (
                _intercept_group(dist, name, wrapped, group, seen, public)
                for public in (False, True)
            )
            monkeypatch.setattr(c10d, name, private)
            monkeypatch.setattr(dist, name, public)
        with pytest.raises(KeyError):
            c10d.get_process_group_ranks(wrapped)
        assert _megatron_optimizer._group_name(wrapped) == group.group_name
        assert megatron.dist is dist
        groups.dp = wrapped
        for child in (
            source["optimizer"].chained_optimizers
            + target["optimizer"].chained_optimizers
        ):
            child.data_parallel_group = child.data_parallel_group_gloo = wrapped
        MegatronCheckpointer.save(tmp_path / "ckpt", source, process_group=wrapped)
        MegatronCheckpointer.load(tmp_path / "ckpt", target, process_group=wrapped)
        assert {
            "get_process_group_ranks",
            "get_rank",
            "get_world_size",
            "get_backend",
            "all_gather_object",
            "all_gather",
        } <= seen
        torch.testing.assert_close(
            target["model"].state_dict(), source["model"].state_dict(), rtol=0, atol=0
        )
        for a, b in zip(
            source["optimizer"].chained_optimizers,
            target["optimizer"].chained_optimizers,
            strict=True,
        ):
            torch.testing.assert_close(
                a.optimizer.state_dict(), b.optimizer.state_dict(), rtol=0, atol=0
            )
    finally:
        monkeypatch.undo()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "anonymous", [False, True], ids=["none-and-world", "anonymous-subgroups"]
)
def test_optimizer_exchange_group_identity(tmp_path, anonymous):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.spawn(
        _exchange_group_identity, args=(tmp_path, anonymous), nprocs=2
    )


def _exchange_group_identity(rank, tmp_path, anonymous):
    from datetime import timedelta

    torch = pytest.importorskip("torch")
    dist = torch.distributed
    timeout = timedelta(seconds=15)
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timeout,
    )
    try:
        with pytest.MonkeyPatch.context() as mp:
            _check_exchange_group(rank, tmp_path / "ckpt", dist, mp, anonymous, timeout)
    finally:
        dist.destroy_process_group()


def _anonymous_exchange_group(rank, dist, mp, timeout):
    subgroups = [dist.new_group([0, 1], timeout=timeout) for _ in range(2)]
    assert subgroups[0].group_name != subgroups[1].group_name

    class Anonymous(dist.ProcessGroup):
        @property
        def group_name(self):
            raise RuntimeError("unnamed wrapper")

    group, seen = Anonymous(rank, 2), set()
    # Only public queries can see the hidden native group. A collective on
    # the wrong group fails the test immediately instead of hanging Gloo.
    for name in (
        "get_backend",
        "get_process_group_ranks",
        "get_rank",
        "get_world_size",
        "all_reduce",
        "all_to_all_single",
        "all_gather",
        "all_gather_object",
        "barrier",
    ):
        mp.setattr(
            dist,
            name,
            _intercept_group(
                dist, name, group, subgroups[rank], seen, name.startswith("get_")
            ),
        )
    return group, seen


def _check_exchange_group(rank, path, dist, mp, anonymous, timeout):
    import torch
    from tests.gdcp.megatron_worker import _native_state, parallel_groups

    groups = parallel_groups(1)
    state = _native_state(groups, wide=False)
    group, seen = (
        _anonymous_exchange_group(rank, dist, mp, timeout)
        if anonymous
        else (None if rank == 0 else dist.group.WORLD, set())
    )
    for child in state["optimizer"].chained_optimizers:
        child.data_parallel_group = child.data_parallel_group_gloo = group
    if anonymous:
        with pytest.raises(ValueError, match="identify.*exchange process group"):
            MegatronCheckpointer.save(path, state)
        assert {"get_backend", "get_process_group_ranks"} <= seen
        assert not path.exists()
        return
    MegatronCheckpointer.save(path, state)
    target = _native_state(groups, offset=40, lr=0.2, wide=False)
    MegatronCheckpointer.load(path, target)
    for a, b in zip(
        state["optimizer"].chained_optimizers,
        target["optimizer"].chained_optimizers,
        strict=True,
    ):
        torch.testing.assert_close(
            a.optimizer.state_dict(), b.optimizer.state_dict(), rtol=0, atol=0
        )


@pytest.mark.parametrize("fmt", ["dcp", "safetensors", "hf"])
def test_megatron_adam_singleton_stride_roundtrip(tmp_path, fmt):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.Adam(model.parameters())
    storage = torch.tensor([3.0, 5.0, 7.0])
    moment = storage.as_strided((1, 1), (2, 2), 1)
    optimizer.state[model.weight] = {
        "step": torch.tensor(1.0),
        "exp_avg": moment,
        "exp_avg_sq": torch.full_like(moment, 9),
    }
    state = {"model": model, "optimizer": SimpleNamespace(optimizer=optimizer)}
    MegatronCheckpointer.save(tmp_path, state, checkpoint_format=fmt)
    moment.zero_()
    MegatronCheckpointer.load(tmp_path, state)
    assert optimizer.state[model.weight]["exp_avg"].data_ptr() == moment.data_ptr()
    assert storage.tolist() == [3.0, 5.0, 7.0]


def test_strict_model_replica_snapshots(tmp_path):
    pytest.importorskip("torch")
    _run_worker(tmp_path, "replica-snapshots", world_size=2, timeout=60)


def test_large_replica_snapshot_streams_packed_noncontiguous_bytes(monkeypatch):
    torch = pytest.importorskip("torch")
    from hashlib import sha256
    from gdcp.adapters import torch_access as snap

    tensor = torch.arange(36, dtype=torch.float32).reshape(6, 6).T
    expected = tensor.contiguous().view(torch.uint8).numpy().tobytes()
    monkeypatch.setattr(snap, "_MAX_SNAPSHOT_BYTES", 16)
    snapshots = snap.ReplicaSnapshots({"x": len(expected)})
    assert snapshots.capture("x", tensor, writer=True) is None
    tensor.zero_()
    assert snapshots.read(8, 16).numpy().tobytes() == expected[8:24]
    snapshots.close()
    assert snapshots.spool is None
    assert snapshots.digests["x"] == sha256(expected).digest()


def test_megatron_optimizer_shard_digest_handles_singleton_nonunit_stride():
    torch = pytest.importorskip("torch")
    from hashlib import sha256
    from gdcp.adapters._megatron_optimizer import _shard_digest

    storage = torch.tensor([3.0, 5.0, 7.0], dtype=torch.float32)
    moment = storage.as_strided((1, 1), (2, 2), 1)
    expected = sha256(
        torch.tensor([5.0], dtype=torch.float32).view(torch.uint8).numpy()
    ).digest()
    assert _shard_digest(moment) == expected


def test_mixed_optimizer_native_and_elastic_load(tmp_path):
    from hashlib import sha256

    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Mixed optimizer topology changes require Gloo")
    from torch.distributed.checkpoint import FileSystemReader, load
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata
    from safetensors.torch import load_file
    from tests.gdcp.megatron_worker import values

    _run_worker(tmp_path, "mixed-save", world_size=8)
    _run_worker(tmp_path, "mixed-shrink", world_size=4)
    _run_worker(tmp_path, "mixed-grow", world_size=8)
    for name, rows, cols in (
        ("legacy", 2, 24),
        ("dcp", 7, 6),
        ("tp2", 7, 12),
        ("tp8", 13, 3),
    ):
        reader = FileSystemReader(tmp_path / name / "optimizer")
        entry = reader.read_metadata().state_dict_metadata["state.weight.exp_avg"]
        assert isinstance(entry, TensorStorageMetadata)
        assert {(tuple(c.offsets), tuple(c.sizes)) for c in entry.chunks} == {
            ((i, j), (min(rows, 13 - i), cols))
            for i in range(0, 13, rows)
            for j in range(0, 24, cols)
        }
    weight = values((13, 24), 0).bfloat16()
    master = weight.float() + 0.03125
    slots = {
        "main_param": master,
        "exp_avg": master + 1,
        "exp_avg_sq": master + 2,
        "max_exp_avg_sq": master + 3,
    }
    expected = {
        "weight": weight,
        **{"optimizer.state.weight." + k: v for k, v in slots.items()},
    }
    hf = load_file(str(next((tmp_path / "hf").glob("*.safetensors"))))
    for name in ("legacy", "dcp", "tp2", "tp8"):
        restored = {
            key: torch.full_like(v, float("nan")) for key, v in expected.items()
        }
        load(
            {"weight": restored["weight"]},
            checkpoint_id=tmp_path / name / "model",
            no_dist=True,
        )
        tensors = {k: restored["optimizer.state.weight." + k] for k in slots}
        load(
            {"state": {"weight": tensors}},
            checkpoint_id=tmp_path / name / "optimizer",
            no_dist=True,
        )
        for key, tensor in expected.items():
            digest = sha256(tensor.view(torch.uint8).numpy()).digest()
            assert sha256(restored[key].view(torch.uint8).numpy()).digest() == digest
            assert sha256(hf[key].view(torch.uint8).numpy()).digest() == digest


@pytest.mark.parametrize("loading", [False, True])
def test_vocab_exchanges_only_displaced_rows(monkeypatch, loading):
    torch = pytest.importorskip("torch")
    from gdcp.adapters import megatron as adapter

    # Padded rows [0, 4), [4, 8) become [0, 3), [3, 6).
    # A non-contiguous physical tensor must support direct row copies too.
    physical = torch.arange(8).reshape(2, 4).t()
    canonical = physical[:3].clone().contiguous()
    source, target = (canonical, physical) if loading else (physical, canonical)
    expected = source[:3].clone()
    target.fill_(-1)
    batches = []

    def exchange(transport, packed):
        sends, receives = packed[3:5]
        batches.append((sends, receives))
        if loading:
            packed[1].fill_(7)

    monkeypatch.setattr(adapter.optim, "_exchange_packed", exchange)
    topology = SimpleNamespace(tp_size=2, tp_rank=0, dp_cp_size=1)
    spec = SimpleNamespace(shape=(6, 2), vocab_padded_rows=4, dtype=source.dtype)
    transport = adapter.optim.Transport(None, torch.device("cpu"), 0, 2, None)
    adapter._exchange_one_vocab_key(
        SimpleNamespace(world_size=1, coordinator=None),
        transport,
        "embedding",
        spec,
        (0,),
        topology,
        {(0, 0, 0): 0, (0, 1, 0): 1},
        source,
        target,
        loading,
    )
    assert torch.equal(target[:3], expected)
    # int64 travels as bytes.
    assert batches == [([0, 0], [0, 16]) if loading else ([0, 16], [0, 0])]


@pytest.mark.parametrize("change", [None, "gdcp_manifest.json", "objects.json"])
def test_load_reuses_only_unchanged_agreement_metadata(tmp_path, monkeypatch, change):
    torch = pytest.importorskip("torch")
    from gdcp import core, desc

    source = torch.nn.Linear(4, 2)
    target = torch.nn.Linear(4, 2)
    before = target.weight.detach().clone()
    MegatronCheckpointer.save(tmp_path, {"model": source}, checkpoint_format="dcp")
    original = desc._manifest_header
    calls = []

    def read(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(desc, "_manifest_header", read)
    if change:
        agree = core._read_agreement

        def modified(*args, **kwargs):
            result = agree(*args, **kwargs)
            path = tmp_path / change
            path.write_bytes(path.read_bytes() + b" ")
            return result

        monkeypatch.setattr(core, "_read_agreement", modified)
        with pytest.raises(RuntimeError, match="changed after"):
            MegatronCheckpointer.load(tmp_path, {"model": target})
        assert torch.equal(before, target.weight)
    else:
        MegatronCheckpointer.load(tmp_path, {"model": target})
        assert torch.equal(source.weight, target.weight)
    assert len(calls) == 1


def test_replica_snapshots_bound_inflight_and_hash_private_bytes(monkeypatch):
    torch = pytest.importorskip("torch")
    from hashlib import sha256
    from threading import Barrier
    from gdcp.adapters import torch_access as snap, access_checks

    monkeypatch.setattr(access_checks, "_HASH_WORKERS", 2)
    monkeypatch.setattr(snap, "_MAX_SNAPSHOT_BYTES", 16)
    both = Barrier(2)

    def digest(view):
        both.wait(timeout=5)
        return sha256(view).digest()

    monkeypatch.setattr(snap, "_hash", digest)
    snapshots = snap.ReplicaSnapshots(dict.fromkeys(range(6), 8))
    for key in range(6):
        data = torch.full((8,), key, dtype=torch.uint8)
        snapshots.capture(key, data, writer=key % 2 == 0)
        data.zero_()
        snapshots.release()
        assert snapshots.queue.pending_bytes <= 16
        assert len(snapshots.queue.pending) <= 2
    snapshots.close()
    assert snapshots.digests == {i: sha256(bytes([i]) * 8).digest() for i in range(6)}


def test_replica_snapshots_drain_after_first_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    from gdcp.adapters import torch_access as snap

    done = []

    def fail(view):
        done.append(view[0])
        raise ValueError(f"failure {view[0]}")

    monkeypatch.setattr(snap, "_hash", fail)
    snapshots = snap.ReplicaSnapshots({0: 1, 1: 1})
    for key in range(2):
        snapshots.capture(key, torch.tensor([key], dtype=torch.uint8), writer=False)
    with pytest.raises(ValueError, match="failure 0"):
        snapshots.close()
    assert sorted(done) == [0, 1]
    assert not snapshots.queue.pending


def test_manifest_snapshot_consumption(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp import desc

    MegatronCheckpointer.save(
        tmp_path, {"model": torch.nn.Linear(4, 2)}, checkpoint_format="dcp"
    )
    snapshot = desc._ManifestSnapshot(tmp_path, ["model"])
    assert snapshot.format == "dcp"
    before = snapshot.read()
    assert snapshot.take(tmp_path) is before
    assert not snapshot.sources
    with pytest.raises(RuntimeError, match="consumed"):
        snapshot.read()
    with pytest.raises(RuntimeError, match="consumed"):
        snapshot.take(tmp_path)


def test_sparse_gather_and_all_to_all_threshold(tmp_path):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.spawn(_tiny_exchange_worker, args=(tmp_path,), nprocs=3)


def _tiny_exchange_worker(rank, root):
    from itertools import product
    import torch
    from gdcp.adapters import _megatron_optimizer as opt

    opt.dist.init_process_group(
        "gloo", init_method=(root / "exchange").as_uri(), rank=rank, world_size=3
    )
    try:
        transport = opt.Transport.build(None, torch.device("cpu"), rank, 3)
        for dtype, gather in product((torch.int16, torch.float32), (True, False)):
            _check_tiny_exchange(opt, transport, dtype, gather)
        _check_tiny_abort(opt, transport, packing=True)
        _check_tiny_abort(opt, transport, packing=False)
    finally:
        opt.dist.destroy_process_group()


def _check_tiny_exchange(opt, transport, dtype, gather):
    import torch
    from unittest.mock import patch

    batch = [
        opt.Transfer("x", 0, 2, 1, 0, 3),
        opt.Transfer("x", 1, 2, 0, 3, 1),
        opt.Transfer("x", 0, 1, 0, 0, 1),
    ]
    src = (torch.arange(8, dtype=dtype) + 10 * transport.rank)[::2]
    out = torch.full((8,), -1, dtype=dtype)[::2]

    def read(item):
        return src.narrow(0, item.input_offset, item.count)

    def write(item, payload):
        out.narrow(0, item.output_offset, item.count).copy_(payload)

    budget = 4 * dtype.itemsize * 3
    name = "all_gather" if gather else "all_to_all_single"
    with (
        patch.object(
            opt, "_SMALL_EXCHANGE_GATHER_BUDGET", budget if gather else budget - 1
        ),
        patch.object(opt.dist, name, wraps=getattr(opt.dist, name)) as call,
    ):
        packed = opt._pack_exchange(
            transport,
            batch,
            read,
            torch.empty(4, dtype=dtype),
            torch.empty(4, dtype=dtype),
        )
        opt._exchange_packed(transport, packed)
        call.assert_called_once()
        opt._unpack_exchange(packed, write)
    assert out.tolist() == [[-1] * 4, [0, -1, -1, -1], [2, 4, 6, 10]][transport.rank]


def _check_tiny_abort(opt, transport, *, packing):
    import torch
    from unittest.mock import patch
    from gdcp.adapters import megatron

    batch = [opt.Transfer("x", 0, 2, 0, 0, 1)]

    def read(item):
        if packing:
            raise RuntimeError("injected packing fault")
        return torch.ones(1)

    def fail(item, payload):
        raise RuntimeError("injected unpack fault")

    def prepare(pending):
        if pending is not None:
            opt._unpack_exchange(pending, fail)
            return None
        return opt._pack_exchange(
            transport, batch, read, torch.empty(1), torch.empty(1)
        )

    with (
        patch.object(opt.dist, "all_gather", wraps=opt.dist.all_gather) as call,
        pytest.raises(RuntimeError, match="injected|another rank"),
    ):
        megatron._run_vocab_exchange_loop(transport, transport, prepare)
    assert call.call_count == (0 if packing else 1)
    assert transport.coordinator.vote(True)
