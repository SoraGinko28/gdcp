"""Multi-rank Megatron checkpoint workers for Gloo and CUDA/NCCL."""

import os
import sys
from bisect import bisect_right
from datetime import timedelta
from pathlib import Path
from importlib import import_module
from itertools import product
from typing import Any
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributed.distributed_c10d import (
    barrier,
    destroy_process_group,
    get_rank,
    get_world_size,
    init_process_group,
    new_group,
)
from torch import nn

from gdcp import DataAccessorRequest, MegatronCheckpointer
from gdtensor.builder import Err, InvalidArgumentError
from tests.support.gdcp_accessors import MemoryAccessor

FORMATS = ("safetensors", "dcp", "hf")


def rank_group(rows, rank, timeout):
    mine = None
    for members in rows:
        group = new_group(members, timeout=timeout)
        if rank in members:
            mine = group
    assert mine is not None
    return mine


def parallel_groups(tp, *, timeout=None):
    dp = get_world_size() // tp
    rank = get_rank()
    groups = {}
    for axis, rows in (
        ("tp", [list(range(d, tp * dp, dp)) for d in range(dp)]),
        ("dp", [list(range(t * dp, (t + 1) * dp)) for t in range(tp)]),
    ):
        groups[axis] = rank_group(rows, rank, timeout)
    return SimpleNamespace(**groups)


class VocabParallelEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight


class DDP(nn.Module):
    def __init__(self, module, pg_collection):
        super().__init__()
        self.module = module
        self.pg_collection = pg_collection
        self.ddp_config = SimpleNamespace()
        self.synced = False
        self.sync_reset = False

    def start_param_sync(self, *, force_sync):
        assert force_sync
        self.synced = True

    def reset_param_sync_dispatch_state(self):
        assert self.synced
        self.sync_reset = True


def values(shape, offset):
    return (torch.arange(torch.Size(shape).numel()).reshape(shape) + offset) / 8


def tp_local(tensor, dim, stride, tp, rank):
    if dim is None:
        return tensor.clone()
    return torch.cat(
        [part.chunk(tp, dim)[rank] for part in tensor.chunk(stride, dim)], dim
    )


def model(groups, offset, *, device="cpu", wide=False):
    tp = get_world_size(groups.tp)
    rank = get_rank(groups.tp)

    def parameter(shape, dim=None, stride=1, dtype=torch.float32, frozen=False):
        local = tp_local(values(shape, offset), dim, stride, tp, rank)
        result = nn.Parameter(
            local.to(device=device, dtype=dtype), requires_grad=not frozen
        )
        if dim is not None:
            setattr(result, "tensor_model_parallel", True)
            setattr(result, "partition_dim", dim)
            setattr(
                result, "partition_stride", 1
            )  # SwiGLU must infer the stride from config.
        return result

    inner: Any = nn.Module()
    if wide:
        inner.a_wide = parameter((25, 17))
        for index in range(12):
            inner.register_parameter(
                f"extra_{index}", parameter((5, 13), dtype=torch.bfloat16)
            )
    mlp: Any = nn.Module()
    setattr(mlp, "config", SimpleNamespace(gated_linear_unit=True))
    fc1: Any = nn.Module()
    fc1.weight = parameter((16, 3), 0, 2, torch.bfloat16)
    fc1.bias = parameter((16,), 0, 2)
    mlp.linear_fc1 = fc1
    inner.mlp = mlp
    inner.row = parameter((3, 8), 1)
    inner.norm = parameter((1,))
    inner.scalar = parameter(())
    inner.frozen = parameter((2,), frozen=True)
    attention: Any = nn.Module()
    setattr(attention, "config", SimpleNamespace(num_query_groups=4))
    qkv: Any = nn.Module()
    qkv.weight = parameter((16, 2), 0)
    attention.linear_qkv = qkv
    inner.attn = attention
    inner.embedding = VocabParallelEmbedding(parameter((8, 2), 0))
    inner.tied = nn.Module()
    inner.tied.weight = inner.embedding.weight
    inner.register_buffer("counter", torch.tensor(offset, device=device))
    return DDP(inner, groups)


class GradScaler:
    def __init__(self, scale):
        self.scale = torch.tensor([scale], dtype=torch.float32)

    def state_dict(self):
        return {"scale": self.scale}

    def load_state_dict(self, state):
        assert isinstance(state["scale"], torch.Tensor)
        assert state["scale"].shape == (1,)
        self.scale.copy_(state["scale"])


def _fake_group(owner, index, parameters, shards, dp, rank, alias_fp32):
    params = []
    for parameter in parameters:
        # Shift flat shard boundaries away from canonical row boundaries.
        n = parameter.numel()
        start = max(0, (n + 1) * rank // dp - 1)
        end = max(0, (n + 1) * (rank + 1) // dp - 1)
        owner.model_param_gbuf_map[parameter] = (0, torch.float32, 0)
        if start == end:
            continue
        master = parameter.detach().view(-1)[start:end].float()
        if parameter.dtype == torch.bfloat16:
            master.add_(0.03125)
        elif not alias_fp32:
            master = master.clone()
        shards[parameter] = {"param": SimpleNamespace(start=start, end=end)}
        owner.model_param_group_index_map[parameter] = (index, len(params))
        params.append(master)
    return params


def _initialize_fake_slots(optimizer):
    for group in optimizer.param_groups:
        for master in group["params"]:
            optimizer.state[master] = {
                "step": torch.tensor(7.0, dtype=torch.float32),
                "exp_avg": master + 1,
                "exp_avg_sq": master + 2,
                **({"max_exp_avg_sq": master + 3} if group["amsgrad"] else {}),
            }


class DistributedOptimizer:
    def __init__(self, param_groups, group, *, initialized, lr, alias_fp32=True):
        self.data_parallel_group = self.data_parallel_group_gloo = group
        self.grad_scaler = GradScaler(16.0 if lr == 0.01 else 2.0)
        self.model_param_gbuf_map = {}
        self.model_param_group_index_map = {}
        shards, groups = {}, []
        dp, rank = get_world_size(group), get_rank(group)
        for index, (parameters, options) in enumerate(param_groups):
            params = _fake_group(self, index, parameters, shards, dp, rank, alias_fp32)
            groups.append({"params": params, "lr": lr, **options})
        self.gbuf_ranges = [{torch.float32: [{"param_map": shards}]}]
        self.optimizer = torch.optim.AdamW(groups, amsgrad=True)
        if initialized:
            _initialize_fake_slots(self.optimizer)

    def _get_main_param_and_optimizer_states(self, parameter):
        group, idx = self.model_param_group_index_map[parameter]
        master = self.optimizer.param_groups[group]["params"][idx]
        return {"param": master, **self.optimizer.state.get(master, {})}

    def _set_main_param_and_optimizer_states(self, parameter, tensors):
        fields = self._get_main_param_and_optimizer_states(parameter)
        fields.pop("step", None)
        for key, tensor in fields.items():
            tensor.copy_(tensors[key])


def optimizer(model, initialized, lr, *, alias_fp32=True):
    params = [p for p in model.module.parameters() if p.requires_grad]
    return SimpleNamespace(
        chained_optimizers=[
            DistributedOptimizer(
                [(group, {})],
                model.pg_collection.dp,
                initialized=initialized,
                lr=lr,
                alias_fp32=alias_fp32,
            )
            for group in (params[::2], params[1::2])
        ]
    )


def run_matrix(root, groups):
    for fmt, initialized in product(("safetensors", "dcp", "hf"), (True, False)):
        path = root / f"{fmt}-{initialized}"
        source = model(groups[2], 0)
        MegatronCheckpointer.save(
            path,
            {
                "model": [source],
                "optimizer": optimizer(source, initialized, 0.01),
                "extra_state": {"rank": get_rank()},
            },
            checkpoint_format=fmt,
        )
        assert source.synced and source.sync_reset
        for tp in (2, 1, 4):
            _check_matrix_target(path, groups[tp], tp, initialized)


def _check_matrix_target(path, groups, tp, initialized, *, wide=False, alias_fp32=True):
    target = model(groups, 16, wide=wide)
    opt = optimizer(target, not initialized or tp == 1, 0.2, alias_fp32=alias_fp32)
    slots = [
        {master: dict(state) for master, state in child.optimizer.state.items()}
        for child in opt.chained_optimizers
    ]
    refs = dict(target.module.named_parameters())
    pointers = {key: tensor.data_ptr() for key, tensor in refs.items()}
    state = {"model": target, "optimizer": opt, "extra_state": None}
    MegatronCheckpointer.load(path, state)
    assert state["extra_state"] == {"rank": get_rank()}
    expected = model(groups, 0, wide=wide)
    expected_optimizer = optimizer(expected, initialized, 0.01, alias_fp32=alias_fp32)
    for name, param in refs.items():
        assert param.data_ptr() == pointers[name]
        torch.testing.assert_close(
            param,
            dict(expected.module.named_parameters())[name],
            atol=0,
            rtol=0,
        )
    for child, expected_child, original_slots in zip(
        opt.chained_optimizers,
        expected_optimizer.chained_optimizers,
        slots,
        strict=True,
    ):
        _check_fake_child(child, expected_child, original_slots, initialized)


def _check_fake_child(child, expected_child, original_slots, initialized):
    slots = original_slots if initialized else {}
    for master, fields in slots.items():
        for key, tensor in fields.items():
            assert child.optimizer.state[master][key] is tensor
    assert child.optimizer.param_groups[0]["lr"] == 0.01
    torch.testing.assert_close(
        child.grad_scaler.scale, expected_child.grad_scaler.scale
    )
    assert child.grad_scaler.scale.shape == (1,)
    assert (
        child.optimizer.state_dict()["state"].keys()
        == expected_child.optimizer.state_dict()["state"].keys()
    )
    for given, wanted in zip(
        child.optimizer.param_groups[0]["params"],
        expected_child.optimizer.param_groups[0]["params"],
        strict=True,
    ):
        torch.testing.assert_close(given, wanted, atol=0, rtol=0)
        if initialized:
            torch.testing.assert_close(
                child.optimizer.state[given],
                expected_child.optimizer.state[wanted],
                atol=0,
                rtol=0,
            )


def _corrupt_moments(optimizer):
    for child in optimizer.chained_optimizers:
        entry = next(
            (entry for param, entry in child.optimizer.state.items() if param.numel()),
            None,
        )
        if entry is not None:
            entry["exp_avg"] = torch.empty(0)


def _local_optimizer_fields(optimizer, parameter):
    return next(
        (
            child._get_main_param_and_optimizer_states(parameter)
            for child in optimizer.chained_optimizers
            if parameter in child.model_param_group_index_map
        ),
        None,
    )


def run_rejections(root, groups):
    rank = get_rank()
    source = model(groups[2], 0)
    source.module.counter.add_(rank)
    with pytest.raises(ValueError, match="model replica"):
        MegatronCheckpointer.save(root / "buffer", {"model": source})
    MegatronCheckpointer.save(
        root / "allowed", {"model": source}, allow_divergent_model_replicas=True
    )
    source.module.counter.zero_()
    if rank == 0:
        source.module.row.detach().add_(1)
    with pytest.raises(ValueError, match="model replica"):
        MegatronCheckpointer.save(root / "tp-model", {"model": source})
    if rank == 0:
        source.module.row.detach().sub_(1)
    opt = optimizer(source, True, 0.01)
    if rank == 0:
        _corrupt_moments(opt)
    with pytest.raises((RuntimeError, ValueError), match="optimizer"):
        MegatronCheckpointer.save(
            root / "local-error", {"model": source, "optimizer": opt}
        )
    opt = optimizer(source, True, 0.01)
    if rank == 1:
        fields = _local_optimizer_fields(opt, source.module.norm)
        if fields is not None:
            fields["exp_avg"].add_(1)
    with pytest.raises(ValueError, match="optimizer replica"):
        MegatronCheckpointer.save(
            root / "tp-optimizer",
            {"model": source, "optimizer": opt},
            allow_divergent_model_replicas=True,
        )
    source = model(groups[4], 0)
    for count in (2, 6):
        source.module.attn.config.num_query_groups = count
        with pytest.raises(NotImplementedError, match=f"num_query_groups={count}"):
            MegatronCheckpointer.save(root / "gqa", {"model": source})


def run_foreign_and_vocab(root, groups):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from gdcp import FSDP2Checkpointer

    mesh = init_device_mesh("cpu", (get_world_size(),))
    plain = nn.Linear(2, 2)
    with torch.no_grad():
        for parameter in plain.parameters():
            parameter.zero_()
    foreign = fully_shard(plain, mesh=mesh)
    target = nn.Linear(2, 2)
    setattr(target, "pg_collection", groups[1])
    for fmt in ("safetensors", "dcp", "hf"):
        path = root / f"fsdp2-{fmt}"
        FSDP2Checkpointer.save(path, {"model": foreign}, checkpoint_format=fmt)
        with pytest.raises(
            (RuntimeError, ValueError),
            match="Megatron model schema|objects key mismatch",
        ):
            MegatronCheckpointer.load(path, {"model": target})

        source = model(groups[2], 0)
        path = root / f"vocab-{fmt}"
        MegatronCheckpointer.save(path, {"model": source}, checkpoint_format=fmt)
        destination = model(groups[4], 16)
        weight = nn.Parameter(torch.zeros((3, 2)))
        setattr(weight, "tensor_model_parallel", True)
        destination.module.embedding.weight = destination.module.tied.weight = weight
        with pytest.raises(ValueError, match="padded vocabulary size changed"):
            MegatronCheckpointer.load(path, {"model": destination})


def run_two_rank_regressions(root, groups):
    from gdcp import _hdfs
    from gdcp.adapters import _torch_runtime as runtime, megatron

    rank = get_rank()
    source = model(groups, 0)
    checkpoint = root / "model-only"
    MegatronCheckpointer.save(checkpoint, {"model": source})
    if rank == 0:
        error, message = NotImplementedError, "cp_size"
    else:
        error, message = RuntimeError, "another rank failed during state preparation"
    with pytest.raises(error, match=message):
        MegatronCheckpointer.load(
            checkpoint, {"model": model(groups, 8)}, cp_size=2 if rank == 0 else 1
        )

    def require_client():
        if rank == 0:
            raise ImportError("missing rank-local HDFS client")

    error = ImportError if rank == 0 else RuntimeError
    message = (
        "rank-local HDFS client"
        if rank == 0
        else "another rank failed during state preparation"
    )
    with (
        patch.object(_hdfs, "require_client", require_client),
        pytest.raises(error, match=message),
    ):
        MegatronCheckpointer.save("hdfs://example/unused", {"model": source})

    dense = DDP(nn.Linear(2, 2), groups)
    opt = DistributedOptimizer(
        [(list(dense.parameters()), {})], groups.dp, initialized=True, lr=0.01
    )
    ctx = runtime._context()
    state = megatron.MegatronAdapter().describe({"model": dense, "optimizer": opt}, ctx)
    with (
        patch.object(megatron, "gather", side_effect=AssertionError("replica gather")),
        patch.object(
            megatron, "owned_digest", side_effect=AssertionError("replica digest")
        ),
    ):
        megatron._verify_replicas(state.components, ctx, "optimizer")

    opt = optimizer(source, True, 0.01, alias_fp32=False)
    for child in opt.chained_optimizers:
        if rank == 0 and source.module.row in child.model_param_group_index_map:
            master = child._get_main_param_and_optimizer_states(source.module.row)[
                "param"
            ]
            master[0] = -0.0  # The model contains +0.0 in the same position.
    checkpoint = root / "inconsistent-master"
    MegatronCheckpointer.save(checkpoint, {"model": source, "optimizer": opt})

    target = model(groups, 8)
    opt = optimizer(target, True, 0.2)
    before = [
        {
            "state": {
                key: {field: tensor.clone() for field, tensor in entry.items()}
                for key, entry in child.optimizer.state_dict()["state"].items()
            },
            "param_groups": child.optimizer.state_dict()["param_groups"],
        }
        for child in opt.chained_optimizers
    ]
    low_precision_param = target.module.mlp.linear_fc1.weight
    master = next(
        child._get_main_param_and_optimizer_states(low_precision_param)["param"]
        for child in opt.chained_optimizers
        if low_precision_param in child.model_param_group_index_map
    )
    master_before = master.clone()
    row_pointer = target.module.row.data_ptr()
    error = ValueError if rank == 0 else RuntimeError
    message = (
        "row: checkpoint FP32 model and optimizer main_param disagree"
        if rank == 0
        else "FP32 main_param validation"
    )
    with pytest.raises(error, match=message):
        MegatronCheckpointer.load(checkpoint, {"model": target, "optimizer": opt})
    assert target.module.row.data_ptr() == row_pointer
    assert not torch.signbit(target.module.row[0, 0])
    torch.testing.assert_close(
        target.module.state_dict(), source.module.state_dict(), atol=0, rtol=0
    )
    for child, expected in zip(opt.chained_optimizers, before, strict=True):
        torch.testing.assert_close(
            child.optimizer.state_dict(), expected, atol=0, rtol=0
        )
        assert child.grad_scaler.scale.item() == 2.0
    torch.testing.assert_close(master, master_before, atol=0, rtol=0)

    opt = _multi_group(source)
    checkpoint = root / "group-order"
    MegatronCheckpointer.save(checkpoint, {"model": source, "optimizer": opt})
    target = model(groups, 8)
    reordered = _multi_group(target, reverse=True)
    if rank == 0:
        assert all(
            not child.optimizer.param_groups[1]["params"]
            for child in reordered.chained_optimizers
        )
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        MegatronCheckpointer.load(checkpoint, {"model": target, "optimizer": reordered})
    finally:
        torch.set_default_dtype(default_dtype)
    for saved_child, loaded_child in zip(
        opt.chained_optimizers, reordered.chained_optimizers, strict=True
    ):
        _check_reordered_groups(saved_child, loaded_child)


def _multi_group(wrapper, *, reverse=False):
    model = wrapper.module
    children = []
    for index, parameters in enumerate(
        ((model.norm, model.row), (model.scalar, model.mlp.linear_fc1.weight))
    ):
        groups_to_build = [
            (
                [parameters[0]],
                {"lr": 0.01 + 0.1 * index, "amsgrad": True, "fused": True},
            ),
            (
                [parameters[1]],
                {"lr": 0.02 + 0.1 * index, "amsgrad": False, "fused": False},
            ),
        ]
        if reverse:
            groups_to_build = [
                (
                    params,
                    {"amsgrad": not opts["amsgrad"], "fused": not opts["fused"]},
                )
                for params, opts in reversed(groups_to_build)
            ]
        children.append(
            DistributedOptimizer(
                groups_to_build,
                wrapper.pg_collection.dp,
                initialized=not reverse,
                lr=0.2 if reverse else 0.01,
            )
        )
    return SimpleNamespace(chained_optimizers=children)


def _check_reordered_groups(saved_child, loaded_child):
    for saved, loaded in zip(
        saved_child.optimizer.param_groups,
        reversed(loaded_child.optimizer.param_groups),
        strict=True,
    ):
        torch.testing.assert_close(loaded["lr"], saved["lr"], atol=0, rtol=0)
        assert loaded["amsgrad"] == saved["amsgrad"]
        assert loaded["fused"] == saved["fused"]
        for saved_master, loaded_master in zip(
            saved["params"], loaded["params"], strict=True
        ):
            torch.testing.assert_close(loaded_master, saved_master, atol=0, rtol=0)
            expected = dict(saved_child.optimizer.state[saved_master])
            step_dtype = torch.float32 if saved["fused"] else torch.float64
            expected["step"] = expected["step"].to(step_dtype)
            torch.testing.assert_close(
                loaded_child.optimizer.state[loaded_master],
                expected,
                atol=0,
                rtol=0,
            )


def _provider_values(request, name, placeholder, reference):
    if request.component == "optimizer":
        key, field = name.removeprefix("state.").rsplit(".", 1)
        full = reference[key].float()
        if reference[key].dtype == torch.bfloat16:
            full = full + 0.03125
        full = (
            full
            + {"main_param": 0, "exp_avg": 1, "exp_avg_sq": 2, "max_exp_avg_sq": 3}[
                field
            ]
        )
    else:
        full = reference[name]
    raw = full.reshape(-1).view(torch.uint8)
    packed = torch.empty_like(placeholder, device="cpu")
    local = packed.reshape(-1).view(torch.uint8)
    offset = 0
    for start, end in request.ownership[name]:
        local[offset : offset + end - start].copy_(raw[start:end])
        offset += end - start
    return packed


def _check_meta_request(request):
    assert isinstance(request, DataAccessorRequest)
    assert request.component in ("model", "optimizer")
    assert request.mode in ("save", "load")
    assert request.tensors.keys() == request.ownership.keys()
    for key, tensor in request.tensors.items():
        runs = request.ownership[key]
        assert isinstance(runs, tuple)
        assert tensor.device.type == "meta"
        assert (
            sum(end - start for start, end in runs)
            == tensor.numel() * tensor.element_size()
        )
        _check_meta_runs(request, key, runs)


def _check_meta_runs(request, key, runs):
    packed = 0
    for start, end in runs:
        assert request.local_offset(key, start, end - start) == packed
        if end - start > 1:
            assert request.local_offset(key, start + 1, end - start - 1) == packed + 1
        packed += end - start


class _MetaProvider(MemoryAccessor):
    def __init__(self, request, storage, fail):
        super().__init__(request, storage)
        self.fail = fail

    def read_to_buffer(self, global_range, read_to_buffer):
        if self.broken(global_range):
            return Err(InvalidArgumentError("provider", "injected provider failure"))
        return super().read_to_buffer(global_range, read_to_buffer)

    def write_from_buffer(self, global_range, write_from_buffer):
        if self.broken(global_range):
            return Err(InvalidArgumentError("provider", "injected provider failure"))
        return super().write_from_buffer(global_range, write_from_buffer)

    def broken(self, rng):
        return (
            self.fail
            and get_rank() == 0
            and self.request.component == "optimizer"
            and rng.global_tensor_id == "state.mlp.linear_fc1.weight.main_param"
        )


def _meta_provider(reference, *, fail=False, differs=False):
    requests = []

    def factory(request):
        _check_meta_request(request)
        expected = {
            key: _provider_values(request, key, tensor, reference)
            for key, tensor in request.tensors.items()
        }
        if request.component == "optimizer":
            assert request.tensors["state.scalar.main_param"].ndim == 0
        if request.component == "optimizer" and differs and get_rank() == 0:
            expected["state.norm.exp_avg"].add_(1)
        storage = (
            expected
            if request.mode == "save"
            else {key: torch.zeros_like(tensor) for key, tensor in expected.items()}
        )
        accessor = _MetaProvider(request, storage, fail)
        requests.append((accessor, expected))
        return accessor

    return factory, requests


def _meta_state(groups, initialized, lr):
    wrapper = model(groups, 0, device="meta")
    opt = optimizer(wrapper, initialized, lr)
    return {"model": wrapper, "optimizer": opt}


def _check_meta_target(path, groups, reference, initialized, *, strided):
    state = _meta_state(groups, not initialized, 0.2)
    sink, requests = _meta_provider(reference)
    MegatronCheckpointer.load(path, state, data_accessor=sink)
    assert not state["model"].synced and not state["model"].sync_reset
    assert [accessor.request.component for accessor, _ in requests] == [
        "model",
        "optimizer",
    ]
    for accessor, expected in requests:
        assert accessor.writes
        for key, tensor in accessor.storage.items():
            torch.testing.assert_close(tensor, expected[key], atol=0, rtol=0)
    request = requests[1][0].request
    weight = "state.mlp.linear_fc1.weight.main_param"
    if strided:
        assert len(request.ownership[weight]) == 2
    if get_rank(groups.dp) > 0:
        assert request.tensors["state.norm.main_param"].shape == (0,)
        assert not request.ownership["state.norm.main_param"]

    for index, child in enumerate(state["optimizer"].chained_optimizers):
        assert child.grad_scaler.scale.item() == 16
        group = child.optimizer.param_groups[0]
        assert group["lr"] == 0.01
        assert group["capturable" if index == 0 else "fused"]
        for master in group["params"]:
            _check_meta_slots(child.optimizer, master, initialized)


def _check_meta_slots(inner, master, initialized):
    if not initialized:
        assert master not in inner.state
        return
    slots = inner.state[master]
    assert slots["step"].ndim == 0 and slots["step"].device.type == "cpu"
    assert slots["step"].item() == 7
    for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        assert slots[field].device.type == "meta"
        assert slots[field].shape == master.shape


def run_meta(root, groups):
    from gdcp.adapters import _megatron_optimizer as adapter

    reference = model(groups[1], 0).module.state_dict()
    for fmt, initialized in product(FORMATS, (True, False)):
        path = root / f"meta-{fmt}-{initialized}"
        state = _meta_state(groups[2], initialized, 0.01)
        for index, child in enumerate(state["optimizer"].chained_optimizers):
            child.optimizer.param_groups[0]["capturable" if index == 0 else "fused"] = (
                True
            )
        factory, requests = _meta_provider(reference)
        with patch.object(
            adapter, "all_to_all_single", side_effect=AssertionError("meta exchange")
        ):
            MegatronCheckpointer.save(
                path, state, checkpoint_format=fmt, data_accessor=factory
            )
            _check_meta_target(path, groups[2], reference, initialized, strided=False)
            _check_meta_target(path, groups[4], reference, initialized, strided=True)
        assert not state["model"].synced and not state["model"].sync_reset
        assert [accessor.request.component for accessor, _ in requests] == [
            "model",
            "optimizer",
        ]
        assert all(accessor.reads for accessor, _ in requests)

        target = model(groups[1], 16)
        opt = optimizer(target, not initialized, 0.2)
        MegatronCheckpointer.load(path, {"model": target, "optimizer": opt})
        torch.testing.assert_close(
            target.module.state_dict(), reference, atol=0, rtol=0
        )
        expected = optimizer(model(groups[1], 0), initialized, 0.01)
        for child, expected_child in zip(
            opt.chained_optimizers, expected.chained_optimizers, strict=True
        ):
            _check_fake_child(child, expected_child, {}, initialized)

        if initialized:
            _test_meta_provider_failures(root, path, fmt, groups[2], reference)
    _test_meta_rejections(root, groups[2], reference)


def _test_meta_provider_failures(root, path, fmt, groups, reference):
    factory, _ = _meta_provider(reference, fail=True)
    message = "injected provider failure" if get_rank() == 0 else "another rank"
    with pytest.raises(RuntimeError, match=message):
        MegatronCheckpointer.save(
            root / f"provider-save-fault-{fmt}",
            _meta_state(groups, True, 0.01),
            checkpoint_format=fmt,
            data_accessor=factory,
        )
    with pytest.raises(RuntimeError, match=message):
        MegatronCheckpointer.load(
            path, _meta_state(groups, False, 0.2), data_accessor=factory
        )


def _test_meta_rejections(root, groups, reference):
    def untouched(_):
        pytest.fail("invalid optimizer reached provider")

    model_state = model(groups, 16)
    real = {"model": model_state, "optimizer": optimizer(model_state, True, 0.2)}
    mixed = real if get_rank() == 0 else _meta_state(groups, True, 0.2)
    for state in (real, mixed):
        path = root / "rejected"
        with pytest.raises(
            NotImplementedError, match="requires meta optimizer tensors"
        ):
            MegatronCheckpointer.save(path, state, data_accessor=untouched)
        with pytest.raises(
            NotImplementedError, match="requires meta optimizer tensors"
        ):
            MegatronCheckpointer.load(
                root / "meta-hf-True", state, data_accessor=untouched
            )
        assert not path.exists()
    assert not model_state.synced

    for kind in ("step", "grad_scaler", "moment"):
        state = _meta_state(groups, True, 0.01)
        child = state["optimizer"].chained_optimizers[0]
        if get_rank() == 0:
            _corrupt_meta_slot(child, kind)
        if kind == "moment":
            error, message = NotImplementedError, "requires meta optimizer tensors"
        elif get_rank() == 0:
            error, message = ValueError, f"{kind} must be concrete"
        else:
            error, message = (
                RuntimeError,
                "another rank failed during Megatron optimizer discovery",
            )
        with pytest.raises(error, match=message):
            MegatronCheckpointer.save(
                root / "invalid-meta", state, data_accessor=untouched
            )
    factory, _ = _meta_provider(reference, differs=True)
    with pytest.raises(
        ValueError, match=r"optimizer replica differs for state.norm.exp_avg"
    ):
        MegatronCheckpointer.save(
            root / "different-meta-replica",
            _meta_state(groups, True, 0.01),
            data_accessor=factory,
        )


def _corrupt_meta_slot(child, kind):
    fields = next(iter(child.optimizer.state.values()))
    if kind == "step":
        fields["step"] = torch.empty((), device="meta")
    elif kind == "grad_scaler":
        child.grad_scaler.scale = torch.empty((1,), device="meta")
    else:
        fields["exp_avg"] = torch.empty_like(fields["exp_avg"], device="cpu")


def _native_state(groups, *, offset=0, lr=0.01, alias=True, wide=True):
    wrapper = model(groups, offset, wide=wide)
    return {
        "model": wrapper,
        "optimizer": optimizer(wrapper, True, lr, alias_fp32=alias),
        "extra_state": {"rank": get_rank()},
    }


def _ordered_fields(original, *, interleaved):
    def order(state, schema, *, loading):
        fields = original(state, schema, loading=loading)
        if loading:
            return fields
        if interleaved:
            # Phase 2 wrote each parameter's moments before its main_param.
            return dict(sorted(fields.items()))
        scalar = "state.scalar.exp_avg_sq"
        if scalar in fields:
            info = fields.pop(scalar)
            fields[scalar] = info
        return fields

    return order


def run_streaming(root, groups):
    from gdcp import hf
    from gdcp.adapters import _megatron_optimizer as adapter

    stream = adapter.StreamingMegatronOptimizerAccessor
    original_exchange = stream._exchange
    original_arm = stream._gdcp_arm
    original_drain = stream._gdcp_drain
    original_group = hf._group_storage_rows
    completed = []

    def arm(self):
        assert self._send is None and self._receive is None and self._canonical is None
        original_arm(self)

    def exchange(self, window, canonical):
        assert self._canonical is canonical
        original_exchange(self, window, canonical)
        largest = max(field.max_size for field in self.fields.values()) * 4
        total = sum(field.local_size for field in self.fields.values()) * 4
        transport = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self._send, self._receive)
            if tensor is not None
        )
        staged = canonical.numel() * canonical.element_size() + transport
        assert len(self.windows) > 10 and largest > 5 * adapter._WINDOW_BUDGET, (
            self.size,
            len(self.windows),
            largest,
        )
        if self.size == 2:
            assert largest > 10 * adapter._WINDOW_BUDGET
        assert all(
            hasattr(obj, key) is False
            for obj in (self, self.optimizer)
            for key in ("source", "destination", "staging")
        )
        assert transport <= 2 * adapter._WINDOW_BUDGET
        assert staged <= largest + 2 * adapter._WINDOW_BUDGET
        assert staged * 3 < total, (staged, total)
        if canonical.numel() * 4 > adapter._WINDOW_BUDGET:
            assert len(window.keys) == 1 and window.rounds > 4

    def drain(self):
        armed = self._state is adapter._StreamState.ARMED
        original_drain(self)
        assert self._send is None and self._receive is None and self._canonical is None
        assert self._legacy is None
        if armed:
            completed.append((self.loading, self._legacy_order))

    def group_rows(combined, table):
        combined, stored = original_group(combined, table)
        kinds = [
            item.global_tensor_id.startswith("optimizer.")
            for item in combined.table.named_d_tensors
        ]
        toggles = sum(a != b for a, b in zip(kinds, kinds[1:]))
        assert toggles > 1, kinds
        return combined, stored

    with (
        patch.object(adapter, "_WINDOW_BUDGET", 64),
        patch.object(stream, "_gdcp_arm", arm),
        patch.object(stream, "_exchange", exchange),
        patch.object(stream, "_gdcp_drain", drain),
        patch.object(hf, "_group_storage_rows", group_rows),
    ):
        _check_streaming_matrix(root, groups)
    assert (False, False) in completed and (True, False) in completed
    assert completed.count((True, True)) == 2


def _save_stream_fixture(path, state, fmt, *, legacy):
    from gdcp.adapters import _megatron_optimizer as adapter

    fields = adapter.OptimizerState._fields
    with patch.object(
        adapter.OptimizerState, "_fields", _ordered_fields(fields, interleaved=legacy)
    ):
        MegatronCheckpointer.save(
            path,
            state,
            checkpoint_format=fmt,
            **({"max_shard_size": 1024} if fmt == "hf" else {}),
        )


def _check_streaming_matrix(root, groups):
    for fmt in FORMATS:
        path = root / f"windows-{fmt}"
        _save_stream_fixture(path, _native_state(groups[2]), fmt, legacy=False)
        for tp in (1, 2, 4):
            _check_matrix_target(path, groups[tp], tp, True, wide=True)
        _check_matrix_target(path, groups[2], 2, True, wide=True, alias_fp32=False)

    for fmt in ("safetensors", "dcp"):
        path = root / f"valid-legacy-{fmt}"
        _save_stream_fixture(path, _native_state(groups[2]), fmt, legacy=True)
        _check_matrix_target(path, groups[2], 2, True, wide=True)


def _storage_fault(root, path, fmt, groups, *, loading):
    from gdtensor_conn.access import StorageDataAccessor

    original = StorageDataAccessor._file_offset
    hits = 0
    fired = False

    def faulty(self, rng):
        nonlocal hits, fired
        file = self.index.files[rng.file_path]
        index = bisect_right(file.starts, rng.contiguous_payload_offset) - 1
        key = file.slots[index].pos.tensor_id
        selected = (
            get_rank() == 0 and key.removeprefix("optimizer.") == "state.row.main_param"
        )
        hits += int(selected)
        if selected and hits == 2:
            fired = True
            raise OSError("injected optimizer storage fault")
        return original(self, rng)

    message = "injected optimizer storage fault" if get_rank() == 0 else "another rank"
    with (
        patch.object(StorageDataAccessor, "_file_offset", faulty),
        pytest.raises(RuntimeError, match=message),
    ):
        if loading:
            MegatronCheckpointer.load(path, _native_state(groups, offset=12))
        else:
            dst = root / f"storage-fault-{fmt}"
            MegatronCheckpointer.save(dst, _native_state(groups), checkpoint_format=fmt)
    assert fired == (get_rank() == 0)
    barrier()


def _packing_fault(path, groups, *, loading, interrupt=False):
    from gdcp.adapters import _megatron_optimizer as adapter

    stream = adapter.StreamingMegatronOptimizerAccessor
    original_pack = stream._input
    original_exchange = stream._exchange_round
    rounds = 0
    failed = False
    failure = KeyboardInterrupt if interrupt else MemoryError

    def exchange(self, *args):
        nonlocal rounds
        rounds += 1
        return original_exchange(self, *args)

    def faulty(self, *args):
        nonlocal failed
        if get_rank() == 0 and rounds == 2:
            failed = True
            raise failure("injected round-two packing fault")
        return original_pack(self, *args)

    message = "injected round-two packing fault" if get_rank() == 0 else "another rank"
    error = KeyboardInterrupt if interrupt and get_rank() == 0 else RuntimeError
    with (
        patch.object(stream, "_exchange_round", exchange),
        patch.object(stream, "_input", faulty),
        pytest.raises(error, match=message),
    ):
        if loading:
            MegatronCheckpointer.load(path, _native_state(groups, offset=12))
        else:
            MegatronCheckpointer.save(path, _native_state(groups))
    assert failed == (get_rank() == 0)
    assert rounds == 2
    barrier()


def _session_fault(path, fmt, groups, *, publishing):
    from gdcp import backend, desc, hf
    from gdcp.adapters import _megatron_optimizer as adapter
    from gdtensor_conn.iobackend import FileIO

    stream = adapter.StreamingMegatronOptimizerAccessor
    original_arm = stream._gdcp_arm
    arms = 0

    def arm(self):
        nonlocal arms
        arms += 1
        original_arm(self)

    def selected(path):
        return get_rank() == 0 and (fmt == "hf" or "optimizer" in Path(path).parts)

    real_create = FileIO.create_staging

    def create(self, path, size):
        if selected(path):
            raise OSError("injected optimizer session fault")
        return real_create(self, path, size)

    def publish(self):
        if selected(self.root):
            raise OSError("injected optimizer session fault")
        return original(self)

    def write_metadata(path, data):
        if Path(path).name == ".metadata" and selected(path):
            raise OSError("injected optimizer session fault")
        return original(path, data)

    if not publishing:
        owner, method, fault = FileIO, "create_staging", create
    elif fmt == "dcp":
        owner, method, fault = desc, "atomic_write", write_metadata
    else:
        owner = hf._HFSaveSession if fmt == "hf" else backend._CoordinatedSaveSession
        method, fault = "_after_barrier", publish
    original = getattr(owner, method)
    message = "injected optimizer session fault" if get_rank() == 0 else "another rank"
    with (
        patch.object(owner, method, fault),
        patch.object(stream, "_gdcp_arm", arm),
        pytest.raises(RuntimeError, match=message),
    ):
        MegatronCheckpointer.save(path, _native_state(groups), checkpoint_format=fmt)
    assert arms == int(publishing)
    assert not path.exists()
    barrier()


def _alias_mismatch(root, fmt, groups, *, legacy):
    source = _native_state(groups, alias=False)
    if get_rank() == 0:
        row = source["model"].module.row
        child = next(
            c
            for c in source["optimizer"].chained_optimizers
            if row in c.model_param_group_index_map
        )
        child._get_main_param_and_optimizer_states(row)["param"][0] = -0.0
    path = root / f"mismatch-{fmt}-{legacy}"
    _save_stream_fixture(path, source, fmt, legacy=legacy)
    target = _native_state(groups, offset=8, lr=0.2)
    children = target["optimizer"].chained_optimizers
    before = []
    for child in children:
        state = child.optimizer.state_dict()
        state["state"] = {
            index: {field: tensor.clone() for field, tensor in slots.items()}
            for index, slots in state["state"].items()
        }
        before.append(state)
    masters = (
        child._get_main_param_and_optimizer_states(parameter)["param"]
        for child in children
        for parameter in child.model_param_group_index_map
        if parameter.dtype == torch.bfloat16
    )
    detached = [(master, master.clone()) for master in masters]

    error = ValueError if get_rank() == 0 else RuntimeError
    message = (
        "row: checkpoint FP32 model and optimizer main_param disagree"
        if get_rank() == 0
        else "FP32 main_param validation"
    )
    with pytest.raises(error, match=message):
        MegatronCheckpointer.load(path, target)

    torch.testing.assert_close(
        target["model"].module.state_dict(),
        source["model"].module.state_dict(),
        atol=0,
        rtol=0,
    )
    assert not torch.signbit(target["model"].module.row[0, 0])
    for child, previous in zip(children, before, strict=True):
        torch.testing.assert_close(
            child.optimizer.state_dict(), previous, atol=0, rtol=0
        )
        assert child.grad_scaler.scale.item() == 2
        assert child.optimizer.param_groups[0]["lr"] == 0.2
    assert detached
    for master, previous in detached:
        torch.testing.assert_close(master, previous, atol=0, rtol=0)


def run_streaming_faults(root, groups, tp_groups):
    from gdcp.adapters import _megatron_optimizer as adapter

    with patch.object(adapter, "_WINDOW_BUDGET", 64):
        for fmt in FORMATS:
            _format_faults(root, fmt, groups, tp_groups)
        _packing_fault(root / "fault-source-safetensors", tp_groups, loading=True)
        _packing_fault(root / "packing-save", groups, loading=False)
        _packing_fault(
            root / "packing-interrupt", groups, loading=False, interrupt=True
        )


def _format_faults(root, fmt, groups, tp_groups):
    path = root / f"fault-source-{fmt}"
    MegatronCheckpointer.save(path, _native_state(tp_groups), checkpoint_format=fmt)
    for loading in (False, True):
        _storage_fault(root, path, fmt, tp_groups, loading=loading)
    for publishing in (False, True):
        _session_fault(
            root / f"session-fault-{fmt}-{publishing}",
            fmt,
            groups,
            publishing=publishing,
        )
    for legacy in (False, True):
        _alias_mismatch(root, fmt, groups, legacy=legacy)


def run_real(root):
    from importlib.metadata import version

    from safetensors.torch import load_file

    from gdcp import hf
    from gdcp.desc import read_manifest

    assert version("megatron-core") == "0.20.1"
    mcore_optimizer = import_module("megatron.core.optimizer")
    DynamicGradScaler = import_module(
        "megatron.core.optimizer.grad_scaler"
    ).DynamicGradScaler
    parallel_state = import_module("megatron.core.parallel_state")
    ddp = import_module("megatron.core.distributed")
    GPTModel = import_module("megatron.core.models.gpt").GPTModel
    get_gpt_layer_local_spec = import_module(
        "megatron.core.models.gpt.gpt_layer_specs"
    ).get_gpt_layer_local_spec
    model_parallel_cuda_manual_seed = import_module(
        "megatron.core.tensor_parallel"
    ).model_parallel_cuda_manual_seed
    TransformerConfig = import_module("megatron.core.transformer").TransformerConfig
    Float16Module = import_module("megatron.core.transformer.module").Float16Module

    device = torch.device("cuda", torch.cuda.current_device())

    def topology(tp):
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp, expert_tensor_parallel_size=1
        )
        model_parallel_cuda_manual_seed(425)

    def make(tp, lr, query_groups, *, fp16=False):
        seed = 425 if lr == 0.001 else 913
        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        dtype = torch.float16 if fp16 else torch.bfloat16
        config = TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=8,
            num_query_groups=query_groups,
            tensor_model_parallel_size=tp,
            expert_tensor_parallel_size=1,
            ffn_hidden_size=64,
            hidden_dropout=0,
            attention_dropout=0,
            normalization="RMSNorm",
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            bias_activation_fusion=False,
            masked_softmax_fusion=False,
            bf16=not fp16,
            fp16=fp16,
            params_dtype=dtype,
        )
        inner = GPTModel(
            config,
            get_gpt_layer_local_spec(normalization="RMSNorm"),
            vocab_size=64,
            max_sequence_length=8,
            share_embeddings_and_output_weights=True,
        ).to(device=device)
        model = ddp.DistributedDataParallel(
            config,
            ddp.DistributedDataParallelConfig(
                use_distributed_optimizer=True, grad_reduce_in_fp32=True
            ),
            Float16Module(config, inner),
        )
        opt = mcore_optimizer.get_megatron_optimizer(
            mcore_optimizer.OptimizerConfig(
                lr=lr,
                bf16=not fp16,
                fp16=fp16,
                params_dtype=dtype,
                use_distributed_optimizer=True,
                clip_grad=0.0,
                loss_scale=None,
                initial_loss_scale=16.0 if lr == 0.001 else 2.0,
                loss_scale_window=2,
            ),
            [model],
            use_gloo_process_groups=False,
        )
        return {"model": model, "optimizer": opt}

    def step(state, *, gather_logits=False):
        model, opt = state["model"], state["optimizer"]
        opt.zero_grad()
        model.zero_grad_buffer()
        tokens = torch.arange(8, device=device).reshape(1, -1)
        mask = torch.ones(8, 8, dtype=torch.bool, device=device).triu(1)[None, None]
        if gather_logits:
            logits = model(tokens, tokens, mask, runtime_gather_output=True)
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), (tokens + 1).flatten()
            )
        else:
            loss = model(tokens, tokens, mask, labels=(tokens + 1)).mean()
        opt.scale_loss(loss).backward()
        ddp.finalize_model_grads([model])
        assert opt.step()[0]
        return loss.detach()

    def parameters(state):
        return dict(state["model"].module.module.named_parameters())

    def children(state):
        optimizer = state["optimizer"]
        return getattr(optimizer, "chained_optimizers", (optimizer,))

    def main_states(state):
        params = parameters(state)
        return {
            name: {
                key: value.detach().clone()
                for key, value in child._get_main_param_and_optimizer_states(
                    param
                ).items()
            }
            for child in children(state)
            for name, param in params.items()
            if param in child.model_param_group_index_map
        }

    def scaler_states(state, *, fp16):
        if not fp16:
            return []
        scalers = []
        for child in children(state):
            scaler = child.grad_scaler
            assert isinstance(scaler, DynamicGradScaler)
            assert scaler.scale.shape == (1,)
            scalers.append({**scaler.state_dict(), "scale": scaler.scale.clone()})
        return scalers

    def bits(tensor):
        dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
            tensor.element_size()
        ]
        return tensor.detach().contiguous().view(dtype)

    def snapshot(state, *, fp16):
        return (
            {name: bits(param).clone() for name, param in parameters(state).items()},
            {
                name: {key: bits(tensor) for key, tensor in fields.items()}
                for name, fields in main_states(state).items()
            },
            scaler_states(state, fp16=fp16),
        )

    def load_preserving_buffers(path, target):
        pointers = {key: param.data_ptr() for key, param in parameters(target).items()}
        MegatronCheckpointer.load(path, target)
        assert pointers == {
            key: param.data_ptr() for key, param in parameters(target).items()
        }

    @torch.no_grad()
    def make_fp16_forward_exact(state):
        # Keep one attention/MLP block active so switching TP only adds zero
        # to the row-parallel projections, avoiding FP16 reduction roundoff.
        layer = state["model"].module.module.decoder.layers[0]
        attention, mlp = layer.self_attention, layer.mlp
        for param in attention.linear_qkv.parameters():
            param.chunk(2, dim=0)[1].zero_()
        attention.linear_proj.weight.chunk(2, dim=1)[1].zero_()
        for param in mlp.linear_fc1.parameters():
            gate, value = param.chunk(2, dim=0)
            gate.chunk(2, dim=0)[1].zero_()
            value.chunk(2, dim=0)[1].zero_()
        mlp.linear_fc2.weight.chunk(2, dim=1)[1].zero_()
        state["optimizer"].reload_model_params()

    def check_embedding_shape(path, fmt):
        if get_rank() != 0:
            return
        embedding = "embedding.word_embeddings.weight"
        if fmt == "hf":
            shape = hf.read_headers(path)[embedding]["shape"]
        else:
            tensors = read_manifest(path).components["model"]["tensors"]
            shape = next(
                entry["shape"] for entry in tensors if entry["id"] == embedding
            )
        assert shape == [64, 32]

    def compare_hf(actual, expected, fmt):
        if fmt != "hf" or get_rank() != 0:
            return
        actual_tensors = load_file(actual / "model.safetensors")
        expected_tensors = load_file(expected / "model.safetensors")
        torch.testing.assert_close(
            {key: bits(tensor) for key, tensor in actual_tensors.items()},
            {key: bits(tensor) for key, tensor in expected_tensors.items()},
            atol=0,
            rtol=0,
        )

    def roundtrip_two_gpu(*, fp16):
        modes = ("hf",) if fp16 else ("safetensors", "dcp", "hf")
        checkpoint = root / ("fp16" if fp16 else "bf16")
        paths = {fmt: checkpoint / f"first-{fmt}" for fmt in modes}

        topology(1)
        source = make(1, 0.001, 2, fp16=fp16)
        if fp16:
            make_fp16_forward_exact(source)
        step(source, gather_logits=fp16)
        initial = snapshot(source, fp16=fp16)
        for fmt, path in paths.items():
            MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
            check_embedding_shape(path, fmt)
        expected_loss = step(source, gather_logits=fp16)
        after_step = snapshot(source, fp16=fp16)
        for path in paths.values():
            target = make(1, 0.05, 2, fp16=fp16)
            load_preserving_buffers(path, target)
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), initial, atol=0, rtol=0
            )
            torch.testing.assert_close(
                step(target, gather_logits=fp16), expected_loss, atol=0, rtol=0
            )
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), after_step, atol=0, rtol=0
            )
        parallel_state.destroy_model_parallel()

        topology(2)
        for fmt, path in paths.items():
            target = make(2, 0.05, 2, fp16=fp16)
            load_preserving_buffers(path, target)
            torch.testing.assert_close(
                scaler_states(target, fp16=fp16), initial[2], atol=0, rtol=0
            )
            resharded = checkpoint / f"resharded-{fmt}"
            MegatronCheckpointer.save(resharded, target, checkpoint_format=fmt)
            compare_hf(resharded, path, fmt)
            torch.testing.assert_close(
                step(target, gather_logits=fp16),
                expected_loss,
                atol=0 if fp16 else 0.035,
                rtol=0 if fp16 else 0.015,
            )
        parallel_state.destroy_model_parallel()

        topology(1)
        for fmt in modes:
            target = make(1, 0.05, 2, fp16=fp16)
            load_preserving_buffers(checkpoint / f"resharded-{fmt}", target)
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), initial, atol=0, rtol=0
            )
            torch.testing.assert_close(
                step(target, gather_logits=fp16), expected_loss, atol=0, rtol=0
            )
            torch.testing.assert_close(
                snapshot(target, fp16=fp16), after_step, atol=0, rtol=0
            )
        parallel_state.destroy_model_parallel()

    def check_original_layout(tp, target, initial_params, initial_states):
        if tp != 2:
            return
        torch.testing.assert_close(parameters(target), initial_params, atol=0, rtol=0)
        torch.testing.assert_close(main_states(target), initial_states, atol=0, rtol=0)

    def roundtrip(query_groups, targets):
        checkpoint = root / f"gqa-{query_groups}"
        topology(2)
        source = make(2, 0.001, query_groups)
        step(source)
        MegatronCheckpointer.save(checkpoint / "first", source, checkpoint_format="hf")
        initial_params = {
            name: param.detach().clone() for name, param in parameters(source).items()
        }
        initial_states = main_states(source)
        loss = step(source)
        MegatronCheckpointer.save(checkpoint / "next", source)
        parallel_state.destroy_model_parallel()

        for tp in targets:
            topology(tp)
            target = make(tp, 0.05, query_groups)
            load_preserving_buffers(checkpoint / "first", target)
            check_original_layout(tp, target, initial_params, initial_states)
            roundtrip = checkpoint / f"tp{tp}"
            MegatronCheckpointer.save(roundtrip, target, checkpoint_format="hf")
            compare_hf(roundtrip, checkpoint / "first", "hf")
            # Compare the next update to the TP=2 training continuation on this layout.
            torch.testing.assert_close(step(target), loss, atol=0.035, rtol=0.015)
            expected = make(tp, 0.05, query_groups)
            MegatronCheckpointer.load(checkpoint / "next", expected)
            torch.testing.assert_close(
                parameters(target), parameters(expected), atol=0.002, rtol=0.08
            )
            torch.testing.assert_close(
                main_states(target), main_states(expected), atol=0.002, rtol=0.1
            )
            parallel_state.destroy_model_parallel()

    if get_world_size() == 2:
        roundtrip_two_gpu(fp16=False)
        roundtrip_two_gpu(fp16=True)
    else:
        roundtrip(2, (2, 1))
        roundtrip(4, (4,))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if sys.argv[2] == "real":
        torch.cuda.set_device(rank)
        backend = "nccl"
    else:
        backend = "gloo"
    timeout = (
        timedelta(seconds=30)
        if sys.argv[2] in ("meta", "streaming", "streaming-faults")
        else None
    )
    init_process_group(
        backend,
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    try:
        if backend == "nccl":
            run_real(root)
        elif sys.argv[2] == "streaming-faults":
            run_streaming_faults(
                root,
                parallel_groups(1, timeout=timeout),
                parallel_groups(2, timeout=timeout),
            )
        elif sys.argv[2] in ("meta", "streaming"):
            groups = {tp: parallel_groups(tp, timeout=timeout) for tp in (1, 2, 4)}
            (run_meta if sys.argv[2] == "meta" else run_streaming)(root, groups)
        elif world_size == 2:
            run_two_rank_regressions(root, parallel_groups(1))
        else:
            groups = {tp: parallel_groups(tp) for tp in (1, 2, 4)}
            run_matrix(root, groups)
            run_rejections(root, groups)
            run_foreign_and_vocab(root, groups)
    finally:
        destroy_process_group()
