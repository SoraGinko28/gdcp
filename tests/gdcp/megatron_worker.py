"""Multi-rank Megatron checkpoint workers for Gloo and CUDA/NCCL."""

import io
import os
import sys
from bisect import bisect_right
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from time import monotonic, sleep
from importlib import import_module
from itertools import product
from typing import Any, cast
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed.distributed_c10d as c10d
from torch.distributed.distributed_c10d import (
    broadcast_object_list,
    all_gather_object,
    barrier,
    broadcast,
    destroy_process_group,
    get_process_group_ranks,
    get_rank,
    get_world_size,
    init_process_group,
    new_group,
)
from torch import nn

from tests.support.gdcp_launch import finish_gloo_work

from gdcp import DataAccessorRequest, MegatronCheckpointer
from gdtensor.builder import Err, InvalidArgumentError
from tests.support.gdcp_accessors import MemoryAccessor

FORMATS = ("safetensors", "dcp", "hf")


def rank_group(rows, rank, timeout, *, optional=False):
    mine = None
    for members in rows:
        group = new_group(members, timeout=timeout)
        if rank in members:
            mine = group
    if not optional:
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
    setattr(
        attention,
        "config",
        SimpleNamespace(num_query_groups=4, num_attention_heads=8, kv_channels=1),
    )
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


def _fake_group(owner, index, parameters, shards, dp, rank, alias_fp32, cut_shift):
    params = []
    for parameter in parameters:
        # Shift flat shard boundaries away from canonical row boundaries.
        n = parameter.numel()
        start = max(0, min(n, (n + 1) * rank // dp - 1 + cut_shift)) if rank else 0
        end = (
            max(0, min(n, (n + 1) * (rank + 1) // dp - 1 + cut_shift))
            if rank + 1 < dp
            else n
        )
        owner.model_param_gbuf_map[parameter] = (0, torch.float32, 0)
        if start == end:
            continue
        master = parameter.detach().view(-1)[start:end].float()
        if parameter.dtype in (torch.float16, torch.bfloat16):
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
    ddp_config: SimpleNamespace
    distributed_optimizer_instance_id: int
    grad_scaler: GradScaler | None

    def __init__(
        self, param_groups, group, *, initialized, lr, alias_fp32=True, cut_shift=0
    ):
        self.data_parallel_group = self.data_parallel_group_gloo = group
        self.grad_scaler = GradScaler(16.0 if lr == 0.01 else 2.0)
        self.model_param_gbuf_map = {}
        self.model_param_group_index_map = {}
        shards, groups = {}, []
        dp, rank = get_world_size(group), get_rank(group)
        for index, (parameters, options) in enumerate(param_groups):
            params = _fake_group(
                self, index, parameters, shards, dp, rank, alias_fp32, cut_shift
            )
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


def _drop_frozen_state(optimizer, groups):
    for frozen in (p for params, _ in groups for p in params if not p.requires_grad):
        optimizer.state.pop(frozen)


def _split_fp16_group(group, model_by_master):
    models, masters, fp32 = [], [], []
    for index, param in enumerate(group["params"]):
        if not param.requires_grad:
            continue
        master = param
        if param.dtype != torch.float32:
            master = param.detach().float().add_(0.03125)
            models.append(param)
            masters.append(master)
            group["params"][index] = master
        else:
            fp32.append(param)
        model_by_master[master] = param
    return models, masters, fp32


def _drop_unmapped_state(optimizer, model_by_master):
    for master in (
        m
        for group in optimizer.param_groups
        for m in group["params"]
        if m not in model_by_master
    ):
        optimizer.state.pop(master)


class FP32Optimizer:
    def __init__(self, groups, *, initialized, lr):
        self.optimizer = torch.optim.AdamW(
            [{"params": params, **options} for params, options in groups],
            lr=lr,
            amsgrad=True,
        )
        self.model_by_master = {
            param: param
            for params, _ in groups
            for param in params
            if param.requires_grad
        }
        if initialized:
            _initialize_fake_slots(self.optimizer)
            _drop_frozen_state(self.optimizer, groups)


class Float16OptimizerWithFloat16Params(FP32Optimizer):
    def __init__(self, groups, *, initialized, lr, scaled):
        super().__init__(groups, initialized=False, lr=lr)
        self.grad_scaler = GradScaler(16 if lr == 0.01 else 2) if scaled else None
        self.float16_groups = []
        self.fp32_from_float16_groups = []
        self.fp32_from_fp32_groups = []
        self.model_by_master.clear()
        for group in self.optimizer.param_groups:
            models, masters, fp32 = _split_fp16_group(group, self.model_by_master)
            self.float16_groups.append(models)
            self.fp32_from_float16_groups.append(masters)
            self.fp32_from_fp32_groups.append(fp32)
        if initialized:
            _initialize_fake_slots(self.optimizer)
            _drop_unmapped_state(self.optimizer, self.model_by_master)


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


def _mixed_state(groups, offset):
    tp = get_world_size(groups.tp)
    tensor = tp_local(values((13, 24), offset), 1, 1, tp, get_rank(groups.tp))
    weight = nn.Parameter(tensor.bfloat16())
    setattr(weight, "tensor_model_parallel", True)
    setattr(weight, "partition_dim", 1)
    module = nn.Module()
    module.register_parameter("weight", weight)
    child = DistributedOptimizer([([weight], {})], groups.dp, initialized=True, lr=0.01)
    return {"model": DDP(module, groups), "optimizer": child}


def _mixed_bytes(state):
    parameter = state["model"].module.weight
    tensors = state["optimizer"]._get_main_param_and_optimizer_states(parameter)
    return {
        key: t.detach().reshape(-1).view(torch.uint8).numpy().tobytes()
        for key, t in dict(tensors, model=parameter).items()
    }


def _mixed_load(path, groups):
    state = _mixed_state(groups, 32)
    for slots in state["optimizer"].optimizer.state.values():
        slots["step"].zero_()
    MegatronCheckpointer.load(path, state)
    assert _mixed_bytes(state) == _mixed_bytes(_mixed_state(groups, 0))
    return state


def _save_legacy_mixed(path, source):
    from gdcp import policy
    from gdtensor.builder import Shard

    # Reproduce the pre-grid policy for the optimizer, keeping model columns.
    original = policy._storage_geometry

    def legacy(tensor, world_size, **kwargs):
        if tensor.placements == [Shard(1), Shard(0)]:
            return [Shard(0)], None
        return original(tensor, world_size, **kwargs)

    with patch.object(policy, "_storage_geometry", legacy):
        MegatronCheckpointer.save(path, source, checkpoint_format="dcp")


def run_mixed_geometry(root, mode):
    if mode == "mixed-save":
        tp4, tp8 = parallel_groups(4), parallel_groups(8)
        source = _mixed_state(tp4, 0)
        for fmt in FORMATS:
            MegatronCheckpointer.save(root / fmt, source, checkpoint_format=fmt)
            _mixed_load(root / fmt, tp8)
        _save_legacy_mixed(root / "legacy", source)
        _mixed_load(root / "legacy", tp4)
        _mixed_load(root / "legacy", tp8)
        MegatronCheckpointer.save(
            root / "tp8", _mixed_state(tp8, 0), checkpoint_format="dcp"
        )
        _mixed_load(root / "tp8", tp4)
    elif mode == "mixed-shrink":
        tp2 = parallel_groups(2)
        for name in (*FORMATS, "legacy"):
            _mixed_load(root / name, tp2)
        state = _mixed_load(root / "tp8", tp2)
        MegatronCheckpointer.save(root / "tp2", state, checkpoint_format="dcp")
    else:
        for tp in (4, 8):
            _mixed_load(root / "tp2", parallel_groups(tp))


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
    for count in (0, 3, 6):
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
        if reference[key].dtype in (torch.float16, torch.bfloat16):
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
            adapter.dist,
            "all_to_all_single",
            side_effect=AssertionError("meta exchange"),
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
    original_packed = adapter._exchange_packed
    completed = []

    def exchange_packed(transport, packed):
        send_sizes, receive_sizes = packed[3:5]
        assert send_sizes[transport.rank] == receive_sizes[transport.rank] == 0
        original_packed(transport, packed)

    def arm(self):
        assert self._host is None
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
        size = self.transports[window.domain].size
        assert len(self.windows) > 10 and largest > 5 * adapter._WINDOW_BUDGET, (
            size,
            len(self.windows),
            largest,
        )
        if size == 2:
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
        assert self._host is None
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
        patch.object(adapter, "_exchange_packed", exchange_packed),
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


def _per_range_storage_patches():
    """Decline strided storage tiles, forcing one storage call per range."""
    from gdtensor_conn.access import StorageDataAccessor

    def decline(*_args):
        return NotImplemented

    return [
        patch.object(StorageDataAccessor, name, decline)
        for name in ("_read_strided_to_buffer", "_write_strided_from_buffer")
    ]


def _storage_fault(root, path, fmt, groups, *, loading, ranged):
    """Fail one optimizer tensor on rank 0 after part of the copy ran.

    ``ranged`` copies one storage range per row and fails the second range of
    the tensor. Otherwise rows are batched into strided tiles and the first
    tile of that tensor fails after earlier tensors were already copied.
    """
    from gdtensor_conn.access import StorageDataAccessor

    original = StorageDataAccessor._file_offset
    fire_at = 2 if ranged else 1
    hits = 0
    fired = False

    def faulty(self, file_path, start, end):
        nonlocal hits, fired
        file = self.index.files[file_path]
        index = bisect_right(file.starts, start) - 1
        key = file.slots[index].pos.tensor_id
        # Fault after one successful optimizer transfer even when an entire
        # column shard now fits into a single tile.
        selected = get_rank() == 0 and key.removeprefix("optimizer.").startswith(
            "state."
        )
        hits += int(selected)
        if selected and hits == fire_at:
            fired = True
            raise OSError("injected optimizer storage fault")
        return original(self, file_path, start, end)

    message = "injected optimizer storage fault" if get_rank() == 0 else "another rank"
    with ExitStack() as stack:
        for patcher in _per_range_storage_patches() if ranged else ():
            stack.enter_context(patcher)
        stack.enter_context(patch.object(StorageDataAccessor, "_file_offset", faulty))
        stack.enter_context(pytest.raises(RuntimeError, match=message))
        if loading:
            MegatronCheckpointer.load(path, _native_state(groups, offset=12))
        else:
            dst = root / f"storage-fault-{fmt}-{'ranged' if ranged else 'tiled'}"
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
    # The failing DP row stops at the second vote. Other TP rows reach
    # the world verification boundary after their own verification rounds.
    if 0 in get_process_group_ranks(groups.dp):
        assert rounds == 2
    else:
        assert rounds >= 2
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
    for loading, ranged in product((False, True), (True, False)):
        _storage_fault(root, path, fmt, tp_groups, loading=loading, ranged=ranged)
    for publishing in (False, True):
        _session_fault(
            root / f"session-fault-{fmt}-{publishing}",
            fmt,
            groups,
            publishing=publishing,
        )
    for legacy in (False, True):
        _alias_mismatch(root, fmt, groups, legacy=legacy)


def phase4_groups(pp, tp, cp, timeout):
    dp = get_world_size() // (pp * tp * cp)
    shape = (pp, tp, dp, cp)
    cells = dict(
        zip(product(*(range(n) for n in shape)), range(get_world_size()), strict=True)
    )
    rank = get_rank()
    groups = {}
    for axis, name in enumerate(("pp", "tp", "dp", "cp")):
        rows = [
            [cells[coord[:axis] + (i,) + coord[axis + 1 :]] for i in range(shape[axis])]
            for coord in cells
            if coord[axis] == 0
        ]
        groups[name] = rank_group(rows, rank, timeout)
    if cp > 1:
        rows = [
            [cells[p, t, d, c] for d, c in product(range(dp), range(cp))]
            for p, t in product(range(pp), range(tp))
        ]
        groups["dp_cp"] = rank_group(rows, rank, timeout)
    else:
        groups["dp_cp"] = groups["dp"]
    if pp > 1:
        rows = [
            [cells[0, t, d, c], cells[pp - 1, t, d, c]]
            for t, d, c in product(range(tp), range(dp), range(cp))
        ]
        groups["embd"] = rank_group(rows, rank, timeout, optional=True)
    return SimpleNamespace(**groups)


def _phase4_layer(number, query_groups, parameter, *, gate=False):
    layer: Any = nn.Module()
    layer.layer_number = number
    layer.register_buffer("counter", parameter((), offset=number).detach().long())
    layer.norm = parameter((3,), offset=number)
    if number % 2:
        layer.scalar = parameter((), offset=number)
    attention: Any = nn.Module()
    setattr(
        attention,
        "config",
        SimpleNamespace(
            num_attention_heads=8,
            num_query_groups=query_groups,
            kv_channels=2,
            attention_output_gate=gate,
        ),
    )
    qkv_width = (8 + 2 * query_groups + (8 if gate else 0)) * 2
    qkv: Any = nn.Module()
    qkv.weight = parameter((qkv_width, 4), 0, offset=number, dtype=torch.bfloat16)
    qkv.bias = parameter((qkv_width,), 0, offset=number)
    attention.linear_qkv = qkv
    layer.attention = attention
    return layer, qkv.bias


def _phase4_attach_output(inner, decoder, parameter, pp, tied):
    decoder.final_norm = parameter((4,))
    if pp == 1 and tied:
        return
    output: Any = nn.Module()
    weight = parameter((16, 4), 0, offset=0 if tied else 99)
    if tied:
        setattr(weight, "shared_embedding", True)
    output.weight = weight
    inner.output_layer = output


def _phase4_state(
    groups,
    *,
    vpp=1,
    tied=True,
    query_groups=2,
    offset=0,
    lr=0.01,
    initialized=True,
    aliases=True,
    device="cpu",
    gate=False,
) -> dict[str, Any]:
    pp, stage = get_world_size(groups.pp), get_rank(groups.pp)
    tp, tp_rank = get_world_size(groups.tp), get_rank(groups.tp)

    def parameter(shape, dim=None, *, offset=0, dtype=torch.float32):
        tensor = tp_local(values(shape, base_offset + offset), dim, 1, tp, tp_rank)
        result = nn.Parameter(tensor.to(dtype=dtype, device=device))
        if dim is not None:
            setattr(result, "tensor_model_parallel", True)
            setattr(result, "partition_dim", dim)
        return result

    base_offset = offset
    chunks = []
    special = []
    split = {1: (6,), 2: (2, 4), 4: (2, 1, 1, 2)}[pp * vpp]
    for v in range(vpp):
        virtual_stage = v * pp + stage
        start = sum(split[:virtual_stage])
        inner: Any = nn.Module()
        setattr(inner, "share_embeddings_and_output_weights", tied)
        if virtual_stage == 0:
            inner.embedding = nn.Module()
            inner.embedding.word_embeddings = VocabParallelEmbedding(
                parameter((16, 4), 0)
            )
        decoder: Any = nn.Module()
        layers = [
            _phase4_layer(i + 1, query_groups, parameter, gate=gate)
            for i in range(start, start + split[virtual_stage])
        ]
        decoder.layers = nn.ModuleList(layer for layer, _ in layers)
        inner.decoder = decoder
        if virtual_stage == 0:
            special.append(layers[0][1])
        if virtual_stage == pp * vpp - 1:
            _phase4_attach_output(inner, decoder, parameter, pp, tied)

        chunks.append(DDP(inner, groups))

    selected = set(special)
    others = [
        param
        for chunk in chunks
        for param in chunk.module.parameters()
        if param not in selected
    ]
    child = DistributedOptimizer(
        [(others, {"name": "base"}), (special, {"name": "special"})],
        groups.dp_cp,
        initialized=initialized,
        lr=lr,
        alias_fp32=aliases,
        cut_shift=2 if stage == pp - 1 and pp > 1 else 0,
    )
    return {
        "model": chunks if vpp > 1 else chunks[0],
        "optimizer": SimpleNamespace(chained_optimizers=[child]),
    }


def _phase4_chunks(state):
    model = state["model"]
    return model if isinstance(model, list) else [model]


def _phase4_check_target(path, groups, *, process_group=None, **options):
    expected = _phase4_state(groups, **options)
    target = _phase4_state(groups, **options, offset=75, lr=0.2)
    child = target["optimizer"].chained_optimizers[0]
    slots = {master: dict(slots) for master, slots in child.optimizer.state.items()}
    chunks = _phase4_chunks(target)
    pointers = [
        tensor.data_ptr() for chunk in chunks for tensor in chunk.module.parameters()
    ]
    MegatronCheckpointer.load(path, target, process_group=process_group)
    assert pointers == [
        tensor.data_ptr() for chunk in chunks for tensor in chunk.module.parameters()
    ]
    for chunk, original in zip(chunks, _phase4_chunks(expected), strict=True):
        assert chunk.synced and chunk.sync_reset
        torch.testing.assert_close(
            chunk.module.state_dict(), original.module.state_dict(), atol=0, rtol=0
        )
    wanted = expected["optimizer"].chained_optimizers[0]
    for master, fields in slots.items():
        for key, tensor in fields.items():
            assert child.optimizer.state[master][key] is tensor
    _check_phase4_snapshot(child, _phase4_snapshot(wanted))
    for actual_group, expected_group in zip(
        child.optimizer.param_groups, wanted.optimizer.param_groups, strict=True
    ):
        torch.testing.assert_close(
            actual_group["params"], expected_group["params"], atol=0, rtol=0
        )


def _phase4_meta(root, groups, full, fmt):
    from gdcp.desc import read_manifest

    state = _phase4_state(groups, device="meta")
    reference = full["model"].module.state_dict()
    requests = []

    def factory(request):
        _check_meta_request(request)
        expected = {
            key: _provider_values(request, key, tensor, reference)
            for key, tensor in request.tensors.items()
        }
        assert any(
            not runs and request.tensors[key].shape == (0,)
            for key, runs in request.ownership.items()
        )
        buffers = (
            expected
            if request.mode == "save"
            else {key: torch.zeros_like(tensor) for key, tensor in expected.items()}
        )
        accessor = MemoryAccessor(request, buffers)
        requests.append((accessor, expected))
        return accessor

    path = root / f"phase4-meta-{fmt}"
    MegatronCheckpointer.save(path, state, data_accessor=factory, checkpoint_format=fmt)
    target = _phase4_state(groups, device="meta", initialized=False, lr=0.2)
    MegatronCheckpointer.load(path, target, data_accessor=factory)
    assert [(entry.request.mode, entry.request.component) for entry, _ in requests] == [
        ("save", "model"),
        ("save", "optimizer"),
        ("load", "model"),
        ("load", "optimizer"),
    ]
    for accessor, expected in requests[2:]:
        torch.testing.assert_close(accessor.storage, expected, atol=0, rtol=0)
    assert all(
        not chunk.synced for item in (state, target) for chunk in _phase4_chunks(item)
    )
    if fmt != "hf":
        manifest = read_manifest(path)
        assert manifest.logical_shapes["model"]["decoder.layers.0.scalar"] == []


def _phase4_hdfs_one(disk, groups, fmt):
    with pytest.raises(RuntimeError, match="HDFS requires one writer per file"):
        MegatronCheckpointer.save(
            f"hdfs://phase4a/checkpoint-{fmt}",
            _phase4_state(groups),
            checkpoint_format=fmt,
        )
    assert not disk.path(f"/checkpoint-{fmt}").exists()


def _phase4_hdfs(root, groups):
    from gdcp import _hdfs
    from tests.support.hdfs import _DiskClient

    disk = _DiskClient(root / "remote")
    with (
        patch.object(_hdfs, "require_client", lambda: None),
        patch.object(_hdfs, "_client", lambda _: disk),
    ):
        for fmt in FORMATS:
            _phase4_hdfs_one(disk, groups, fmt)


def _phase4_noncontiguous(root, timeout):
    members = [0, 2]
    checkpoint_group = new_group(members, timeout=timeout)
    local = None
    for rank in members:
        group = new_group([rank], timeout=timeout)
        if rank == get_rank():
            local = group
    if local is not None:
        source = SimpleNamespace(
            pp=checkpoint_group,
            tp=local,
            cp=local,
            dp=local,
            dp_cp=local,
            embd=checkpoint_group,
        )
        target = SimpleNamespace(
            pp=local, tp=local, cp=local, dp=checkpoint_group, dp_cp=checkpoint_group
        )
        path = root / "phase4-noncontiguous"
        MegatronCheckpointer.save(
            path, _phase4_state(source), process_group=checkpoint_group
        )
        _phase4_check_target(path, target, process_group=checkpoint_group)
    barrier()


def _wait_for_marker(ready):
    deadline = monotonic() + 10
    while not ready.exists() and monotonic() < deadline:
        sleep(0.01)
    assert ready.exists(), "stage 1 did not reach its phase boundary"


def _phase4_mid_window_fault(root, pp2, source, stream, fmt, loading):
    pack = stream._input
    exchange = stream._exchange_round
    drain = stream._gdcp_drain
    vote = stream._vote_verification
    stage = get_rank(pp2.pp)
    path = root / f"phase4-mid-window-{fmt}"
    if loading:
        MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
    count = 0
    fired = False

    def counted(self, *args):
        nonlocal count
        count += 1
        return exchange(self, *args)

    ready = root / f"phase4-stage-1-ready-{fmt}-{loading}"

    def finished(self):
        drain(self)
        if not loading and stage == 1 and get_rank(pp2.dp_cp) == 0:
            ready.touch()

    def verifying(self):
        if stage == 1 and get_rank(pp2.dp_cp) == 0:
            ready.touch()
        vote(self)

    def faulty(self, *args):
        nonlocal fired
        if get_rank() == 0 and count >= 2 and not fired:
            _wait_for_marker(ready)
            fired = True
            raise OSError("pipeline stage packing fault")
        return pack(self, *args)

    target = _phase4_state(pp2, tied=False, offset=25, lr=0.2) if loading else source
    child = target["optimizer"].chained_optimizers[0]
    before = _phase4_snapshot(child)
    with (
        patch.object(stream, "_input", faulty),
        patch.object(stream, "_exchange_round", counted),
        patch.object(stream, "_gdcp_drain", finished),
        patch.object(stream, "_vote_verification", verifying),
        pytest.raises(RuntimeError, match="pipeline stage packing fault|another rank"),
    ):
        if loading:
            MegatronCheckpointer.load(path, target)
        else:
            MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
    if loading:
        _check_phase4_snapshot(child, before)
    else:
        assert not path.exists()
    assert fired == (get_rank() == 0)
    barrier()


def _phase4_alias_fault(
    root, pp4, source, adapter, original_fields, nonlegacy_fields, fmt, legacy
):
    stream = adapter.StreamingMegatronOptimizerAccessor
    vote = stream._vote_verification
    stage = get_rank(pp4.pp)
    path = root / f"phase4-alias-{fmt}-{legacy}"
    fields = (
        _ordered_fields(original_fields, interleaved=True)
        if legacy
        else nonlegacy_fields
    )
    with patch.object(adapter.OptimizerState, "_fields", fields):
        MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
    target = _phase4_state(pp4, aliases=stage == 3, offset=25, lr=0.2)
    child = target["optimizer"].chained_optimizers[0]
    before = _phase4_snapshot(child)
    error = ValueError if stage == 3 else RuntimeError
    masters = (
        [master for group in child.optimizer.param_groups for master in group["params"]]
        if stage != 3
        else []
    )
    previous = [master.clone() for master in masters]

    def check_legacy(self):
        assert self._legacy_order == legacy
        vote(self)

    with (
        patch.object(stream, "_vote_verification", check_legacy),
        pytest.raises(
            error,
            match="decoder.final_norm: checkpoint FP32 model|FP32 main_param validation",
        ),
    ):
        MegatronCheckpointer.load(path, target)
    _check_phase4_snapshot(child, before)
    torch.testing.assert_close(masters, previous, atol=0, rtol=0)


def _phase4_faults(root, pp2, pp4):
    from gdcp.adapters import _megatron_optimizer as adapter

    # The two endpoints have different native DP cuts even at TP=1.
    state = _phase4_state(pp2)
    stage = get_rank(pp2.pp)
    child = state["optimizer"].chained_optimizers[0]
    if stage == 1 and get_rank(pp2.dp_cp) == 0:
        output = _phase4_chunks(state)[0].module.get_parameter("output_layer.weight")
        child._get_main_param_and_optimizer_states(output)["exp_avg"][0] += 1
    path = root / "phase4-bad-tied"
    with pytest.raises(
        ValueError,
        match=r"replica differs for state\.embedding\.word_embeddings\.weight\.exp_avg",
    ):
        MegatronCheckpointer.save(path, state)
    assert not path.exists()

    source = _phase4_state(pp2, tied=False)
    stream = adapter.StreamingMegatronOptimizerAccessor
    for fmt, loading in product(FORMATS, (False, True)):
        _phase4_mid_window_fault(root, pp2, source, stream, fmt, loading)

    source = _phase4_state(pp4, aliases=False)
    stage = get_rank(pp4.pp)
    if stage == 3:
        norm = _phase4_chunks(source)[0].module.get_parameter("decoder.final_norm")
        child = source["optimizer"].chained_optimizers[0]
        child._get_main_param_and_optimizer_states(norm)["param"][0] += 1
    original_fields = adapter.OptimizerState._fields

    def nonlegacy_fields(state, schema, *, loading):
        fields = original_fields(state, schema, loading=loading)
        return {
            key: fields[key]
            for key in sorted(
                fields,
                key=lambda k: (
                    not (
                        fields[k].field == "main_param"
                        and 3 in state.owners[fields[k].name]
                        and state.specs[fields[k].name].dtype == torch.float32
                    )
                ),
            )
        }

    for fmt, legacy in product(FORMATS, (False, True)):
        if fmt == "hf" and legacy:
            continue
        _phase4_alias_fault(
            root, pp4, source, adapter, original_fields, nonlegacy_fields, fmt, legacy
        )


def _phase4_snapshot(child):
    return (
        {
            index: {field: tensor.clone() for field, tensor in slots.items()}
            for index, slots in child.optimizer.state_dict()["state"].items()
        },
        child.optimizer.state_dict()["param_groups"],
        child.grad_scaler.scale.clone(),
    )


def _check_phase4_snapshot(child, before):
    slots, groups, scale = _phase4_snapshot(child)
    assert groups == before[1]
    torch.testing.assert_close(slots, before[0], atol=0, rtol=0)
    torch.testing.assert_close(scale, before[2], atol=0, rtol=0)


def _run_phase4_matrix(root, fmt, layouts_spec):
    for label, layouts, options in layouts_spec:
        path = root / f"phase4-{label}-{fmt}"
        for groups, vpp in layouts:
            source = _phase4_state(groups, vpp=vpp, **options)
            MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
            assert all(chunk.sync_reset for chunk in _phase4_chunks(source))
            _run_phase4_targets(path, groups, layouts, options)


def _run_phase4_targets(path, groups, layouts, options):
    for target_groups, target_vpp in layouts:
        if target_groups is not groups:
            _phase4_check_target(path, target_groups, vpp=target_vpp, **options)


def run_phase4(root, timeout):
    from gdcp.adapters import _megatron_optimizer as adapter

    pp2tp2, pp1tp2, pp2, pp4, cp2, cp2tp2, tp4, tp1 = (
        phase4_groups(*layout, timeout)
        for layout in (
            (2, 2, 1),
            (1, 2, 1),
            (2, 1, 1),
            (4, 1, 1),
            (1, 1, 2),
            (1, 2, 2),
            (1, 4, 1),
            (1, 1, 1),
        )
    )
    layouts_spec = (
        ("tied", ((pp2tp2, 1), (pp1tp2, 1), (pp2, 2), (pp4, 1)), {}),
        ("untied", ((pp2, 2), (pp1tp2, 1), (pp4, 1)), {"tied": False}),
        ("cp", ((cp2, 1), (pp1tp2, 1), (cp2tp2, 1)), {}),
        ("gqa", ((tp4, 1), (pp1tp2, 1), (tp1, 1)), {"gate": True}),
        ("mqa", ((tp4, 1), (tp1, 1)), {"query_groups": 1}),
    )
    with patch.object(adapter, "_WINDOW_BUDGET", 256):
        _phase4_hdfs(root, pp2)
        _phase4_faults(root, pp2, pp4)
        _phase4_noncontiguous(root, timeout)
        for fmt in FORMATS:
            _run_phase4_matrix(root, fmt, layouts_spec)
            _phase4_meta(root, pp2, _phase4_state(tp1), fmt)

    cp_state = _phase4_state(cp2tp2)
    if get_rank(cp2tp2.cp) == 1:
        _phase4_chunks(cp_state)[0].module.get_buffer("decoder.layers.0.counter").add_(
            1
        )
    with pytest.raises(ValueError, match="Megatron model replica differs"):
        MegatronCheckpointer.save(root / "phase4-bad-cp", {"model": cp_state["model"]})

    stage = get_rank(pp2.pp)
    for invalid in (None, SimpleNamespace(chained_optimizers=[])):
        state = _phase4_state(pp2)
        if stage == 0:
            state["optimizer"] = invalid
        with pytest.raises(
            (NotImplementedError, RuntimeError, ValueError),
            match="requires a supported Megatron optimizer|child inventories disagree|another rank",
        ):
            MegatronCheckpointer.save(root / "phase4-missing-optimizer", state)

    invalid_gqa = _phase4_state(pp2tp2)
    attention = _phase4_chunks(invalid_gqa)[0].module.get_submodule(
        "decoder.layers.0.attention"
    )
    getattr(attention, "config").num_query_groups = 3
    with pytest.raises(NotImplementedError, match="num_query_groups=3.*tp_size=2"):
        MegatronCheckpointer.save(root / "phase4-invalid-gqa", invalid_gqa)

    state = _phase4_state(pp2)
    pp2.pos_embd = pp2.pp
    with pytest.raises(NotImplementedError, match="POS_EMBD"):
        MegatronCheckpointer.save(root / "phase4-pos-embd", state)


def phase5_groups(pp, tp, ep, etp, timeout, *, instances=1):
    per_stage = get_world_size() // pp

    def axis_group(shape, axis, cells, parts=1):
        width = shape[axis] // parts
        return rank_group(
            [
                [
                    cells[(*coord[:axis], i, *coord[axis + 1 :])]
                    for i in range(part * width, (part + 1) * width)
                ]
                for coord in cells
                if coord[axis] == 0
                for part in range(parts)
            ],
            get_rank(),
            timeout,
        )

    dense_shape = (pp, per_stage // tp, tp)
    expert_shape = (pp, per_stage // (ep * etp), ep, etp)
    dense = dict(
        zip(
            product(*(range(n) for n in dense_shape)),
            range(get_world_size()),
            strict=True,
        )
    )
    expert = dict(
        zip(
            product(*(range(n) for n in expert_shape)),
            range(get_world_size()),
            strict=True,
        )
    )
    result = SimpleNamespace(
        **{
            name: axis_group(dense_shape, axis, dense)
            for axis, name in enumerate(("pp", "dp", "tp"))
        }
    )
    result.dp_cp = result.dp
    for axis, name in enumerate(("expt_dp", "ep", "expt_tp"), 1):
        setattr(result, name, axis_group(expert_shape, axis, expert))
    if instances > 1:
        result.intra_dp = axis_group(dense_shape, 1, dense, instances)
        result.intra_expt_dp = axis_group(expert_shape, 1, expert, instances)
    return result


class SequentialMLP(nn.Module):
    pass


class MoELayer(nn.Module):
    local_expert_indices: list[int]
    config: SimpleNamespace


class SharedExpertMLP(nn.Module):
    pass


class TopKRouter(nn.Module):
    pass


def _phase5_attach_vocab(model, parameter, stage, pp, padded_vocab, tied, device):
    model.share_embeddings_and_output_weights = tied
    if stage == 0:
        model.embedding = nn.Module()
        model.embedding.word_embeddings = VocabParallelEmbedding(
            parameter((padded_vocab, 4), 1, 0)
        )
        positions = nn.Embedding(8, 4, device=device)
        model.embedding.position_embeddings = positions
        weight = parameter((8, 4), 5)
        positions.weight = weight
        weight.is_embedding_or_output_parameter = True
    if stage == pp - 1 and (pp > 1 or not tied):
        model.output_layer = nn.Module()
        model.output_layer.weight = parameter((padded_vocab, 4), 1 if tied else 73, 0)
        if not tied:
            model.output_layer.bias = parameter((padded_vocab,), 85, 0)


def _phase5_build_layer(
    number,
    parameter,
    mlp,
    groups,
    ep,
    empty_dense_stage,
    phase6,
    kind,
    dense_parameters,
    device,
):
    layer: Any = nn.Module()
    layer.layer_number = number
    if number == 2:
        moe: Any = MoELayer()
        moe.config = SimpleNamespace(num_moe_experts=4)
        start = get_rank(groups.ep) * (4 // ep)
        moe.local_expert_indices = list(range(start, start + (4 // ep)))
        moe.experts = SequentialMLP()
        moe.experts.local_experts = nn.ModuleList(
            mlp(20 + expert * 17, routed=True) for expert in moe.local_expert_indices
        )
        moe.shared_experts = mlp(82)
        moe.shared_experts.shared_expert_gate = nn.Module()
        gate_weight = parameter((1, 8), 90)
        gate_weight.sequence_parallel = True
        moe.shared_experts.shared_expert_gate.weight = gate_weight
        moe.router = TopKRouter()
        moe.router.weight = parameter((4, 8), 99)
        moe.router.bias = parameter((4,), 102)
        for name, tensor in (
            ("expert_bias", values((4,), 110)),
            ("qb_beta", values((1,), 114)),
            ("tid2eid", torch.arange(8, dtype=torch.long).view(4, 2) % 4),
        ):
            moe.router.register_buffer(name, tensor.to(device))
        moe.router.register_buffer(
            "local_tokens_per_expert", torch.zeros(4, device=device), persistent=False
        )
        layer.mlp = moe
        return layer
    if empty_dense_stage:
        layer.register_buffer("counter", values((8,), 3).to(device))
        return layer
    layer.norm = parameter((8,), 3)
    layer.linear = parameter((8, 8), 7, 0)
    if phase6:
        layer.scalar = parameter((), 9)
        layer.narrow = parameter((1, 4), 13, 1)
        layer.frozen = nn.Parameter(torch.zeros(2, device=device), requires_grad=False)
        if kind != "distributed":
            dense_parameters.insert(1, layer.frozen)
    return layer


def _phase5_build_child(
    expert,
    params,
    groups,
    wrapper,
    kind,
    instances,
    unequal_cuts,
    initialized,
    lr,
    detached,
    phase6,
    precision,
):
    settings = [(params, {"is_expert_parallel": expert})]
    if kind == "distributed":
        dp = groups.expt_dp if expert else groups.dp_cp
        intra = dp
        cut = get_rank(groups.expt_tp) if expert and unequal_cuts else 0
        instance = 0
        if instances > 1:
            intra = groups.intra_expt_dp if expert else groups.intra_dp
            instance = get_rank(dp) // get_world_size(intra)
            cut += instance if unequal_cuts else 0
        child = DistributedOptimizer(
            settings,
            intra,
            initialized=initialized,
            lr=lr,
            alias_fp32=not detached,
            cut_shift=cut,
        )
        if not child.model_param_gbuf_map:
            child.gbuf_ranges = []
        if phase6:
            child.ddp_config = wrapper.ddp_config
            child.distributed_optimizer_instance_id = (
                (instance + 1) % instances if instances > 1 else 0
            )
            child.grad_scaler = (
                child.grad_scaler if precision == torch.float16 else None
            )
        return child
    if kind == "fp32" or (kind == "hybrid" and expert):
        return FP32Optimizer(settings, initialized=initialized, lr=lr)
    return Float16OptimizerWithFloat16Params(
        settings, initialized=initialized, lr=lr, scaled=precision == torch.float16
    )


def _phase5_state(
    groups,
    *,
    offset=0,
    lr=0.01,
    initialized=True,
    device="cpu",
    detached=False,
    unequal_cuts=False,
    empty_dense_stage=False,
    kind="distributed",
    instances=1,
    precision=None,
    phase6=False,
    tied=False,
    expert_bias=True,
    reverse_pipeline=False,
    padded_vocab=None,
):
    tp, etp, ep, pp = (
        get_world_size(group)
        for group in (groups.tp, groups.expt_tp, groups.ep, groups.pp)
    )
    stage = get_rank(groups.pp)
    expert_transport = ep != 1 or etp != tp
    model = cast(Any, nn.Module())
    dense_parameters, expert_parameters = [], []

    def parameter(shape, shift, dim=None, stride=1, *, routed=False):
        group = groups.expt_tp if routed else groups.tp
        local = tp_local(
            values(shape, shift) + offset,
            dim,
            stride,
            get_world_size(group),
            get_rank(group),
        )
        dtype = precision if dim == 0 and (kind != "hybrid" or not routed) else None
        result = cast(Any, nn.Parameter(local.to(device=device, dtype=dtype)))
        result.allreduce = not (routed and expert_transport)
        if dim is not None:
            result.tensor_model_parallel = True
            result.partition_dim = dim
            result.partition_stride = 1
        if result.allreduce:
            dense_parameters.append(result)
        else:
            expert_parameters.append(result)
        return result

    def mlp(shift, *, routed=False):
        layer = cast(Any, nn.Module() if routed else SharedExpertMLP())
        layer.config = SimpleNamespace(gated_linear_unit=True)
        layer.linear_fc1 = nn.Module()
        layer.linear_fc1.weight = parameter((16, 8), shift, 0, 2, routed=routed)
        if not routed or expert_bias:
            layer.linear_fc1.bias = parameter((16,), shift + 3, 0, 2, routed=routed)
        layer.linear_fc2 = nn.Module()
        layer.linear_fc2.weight = parameter((8, 8), shift + 5, 1, routed=routed)
        if not routed or expert_bias:
            layer.linear_fc2.bias = parameter((8,), shift + 7, routed=routed)
        return layer

    model.decoder = nn.Module()
    layers = nn.ModuleList()
    model.decoder.layers = layers
    if padded_vocab is not None:
        _phase5_attach_vocab(model, parameter, stage, pp, padded_vocab, tied, device)
    elif tied:
        model.share_embeddings_and_output_weights = True
        weight = parameter((8, 4), 1, 0)
        # Keep the same canonical embedding dtype at both endpoints.
        weight.tensor_model_parallel = True
        if stage == 0:
            model.embedding = nn.Module()
            model.embedding.word_embeddings = VocabParallelEmbedding(weight)
        else:
            model.output_layer = nn.Module()
            model.output_layer.weight = weight
    number_on_stage = pp - stage if reverse_pipeline else stage + 1
    if padded_vocab is not None:
        layers_per_stage = 4 // pp
        numbers = range(
            stage * layers_per_stage + 1, (stage + 1) * layers_per_stage + 1
        )
    else:
        numbers = range(1, 3) if pp == 1 else (number_on_stage,)
    for number in numbers:
        layers.append(
            _phase5_build_layer(
                number,
                parameter,
                mlp,
                groups,
                ep,
                empty_dense_stage,
                phase6,
                kind,
                dense_parameters,
                device,
            )
        )

    param_groups = [(False, dense_parameters)]
    if expert_transport:
        param_groups.append((True, expert_parameters))
    wrapper = DDP(model, groups)
    if phase6:
        wrapper.ddp_config = SimpleNamespace(
            num_distributed_optimizer_instances=instances,
            use_distributed_optimizer=kind == "distributed",
            overlap_param_gather=True,
        )
    children = [
        _phase5_build_child(
            expert,
            params,
            groups,
            wrapper,
            kind,
            instances,
            unequal_cuts,
            initialized,
            lr,
            detached,
            phase6,
            precision,
        )
        for expert, params in param_groups
    ]
    return {
        "model": wrapper,
        "optimizer": SimpleNamespace(chained_optimizers=children),
    }


def _phase5_children(state):
    return state["optimizer"].chained_optimizers


def _phase5_step_child(child):
    inner = child.optimizer
    for group in inner.param_groups:
        for master in group["params"]:
            master.grad = torch.full_like(master, 0.125)
    inner.step()
    # Emulate DDP's parameter gather after updating each flat Adam shard.
    params = list(child.model_param_gbuf_map)
    updates = []
    for index, param in enumerate(params):
        if param not in child.model_param_group_index_map:
            continue
        span = child.gbuf_ranges[0][torch.float32][0]["param_map"][param]["param"]
        group, order = child.model_param_group_index_map[param]
        updates.append(
            (
                index,
                span.start,
                span.end,
                inner.param_groups[group]["params"][order].detach(),
            )
        )
    peers: list[Any] = [None] * get_world_size(child.data_parallel_group)
    all_gather_object(peers, updates, group=child.data_parallel_group)
    for payload in peers:
        assert payload is not None
        for index, start, end, data in payload:
            params[index].view(-1)[start:end].copy_(data)


@torch.no_grad()
def _phase5_step(state):
    for child in _phase5_children(state):
        _phase5_step_child(child)


def _phase5_check(actual, expected):
    torch.testing.assert_close(
        actual["model"].module.state_dict(),
        expected["model"].module.state_dict(),
        atol=0,
        rtol=0,
    )
    for child, wanted in zip(
        _phase5_children(actual), _phase5_children(expected), strict=True
    ):
        assert (
            child.optimizer.param_groups[0]["is_expert_parallel"]
            is wanted.optimizer.param_groups[0]["is_expert_parallel"]
        )
        _check_fake_child(child, wanted, {}, True)


def _phase5_roundtrip_pair(root, layouts, fmt, source_index, target_index):
    source_groups, target_groups = layouts[source_index], layouts[target_index]
    path = root / f"roundtrip-{fmt}-{source_index}-{target_index}"
    source = _phase5_state(source_groups)
    MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
    target = _phase5_state(target_groups, offset=10, lr=0.2, initialized=False)
    expected = _phase5_state(target_groups)
    MegatronCheckpointer.load(path, target)
    assert target["model"].synced and target["model"].sync_reset
    _phase5_check(target, expected)
    _phase5_step(target)
    _phase5_step(expected)
    _phase5_check(target, expected)
    if fmt != "hf":
        return
    from safetensors.torch import load_file

    _phase5_step(source)
    source_next, target_next = path / "source-next", path / "target-next"
    MegatronCheckpointer.save(source_next, source, checkpoint_format="hf")
    MegatronCheckpointer.save(target_next, target, checkpoint_format="hf")
    if get_rank() == 0:
        torch.testing.assert_close(
            load_file(target_next / "model.safetensors"),
            load_file(source_next / "model.safetensors"),
            atol=0,
            rtol=0,
        )


def _inject_merge_conflict(expert, conflict):
    if conflict == "lr":
        expert.optimizer.param_groups[0]["lr"] *= 2
    elif conflict == "step":
        for slots in expert.optimizer.state.values():
            slots["step"] += 1
    else:
        expert.grad_scaler.scale.mul_(2)


def _phase5_roundtrips(root, layouts):
    equal, split, _, _ = layouts
    pairs = ((0, 1), (1, 0), (1, 2), (2, 1), (1, 3), (3, 1))
    for fmt, (source_index, target_index) in product(FORMATS, pairs):
        _phase5_roundtrip_pair(root, layouts, fmt, source_index, target_index)

    for conflict in ("lr", "step", "grad_scaler"):
        source = _phase5_state(split)
        _inject_merge_conflict(_phase5_children(source)[1], conflict)
        path = root / f"merge-conflict-{conflict}"
        MegatronCheckpointer.save(path, source)
        target = _phase5_state(equal, offset=30, lr=0.2)
        before = _phase5_state(equal, offset=30, lr=0.2)
        with pytest.raises(ValueError, match=conflict):
            MegatronCheckpointer.load(path, target)
        torch.testing.assert_close(
            target["model"].module.state_dict(),
            before["model"].module.state_dict(),
            atol=0,
            rtol=0,
        )
        for actual, wanted in zip(
            _phase5_children(target), _phase5_children(before), strict=True
        ):
            _check_phase4_snapshot(actual, _phase4_snapshot(wanted))


def _phase5_meta(root, layouts):
    full, mixed = layouts
    reference = _phase5_state(full)["model"].module.state_dict()
    for fmt in FORMATS:
        requests = []

        def factory(request):
            _check_meta_request(request)
            expected = {
                key: _provider_values(request, key, tensor, reference)
                for key, tensor in request.tensors.items()
            }
            accessor = MemoryAccessor(
                request,
                expected
                if request.mode == "save"
                else {
                    key: torch.zeros_like(tensor) for key, tensor in expected.items()
                },
            )
            requests.append((accessor, expected))
            return accessor

        source = _phase5_state(mixed, device="meta")
        target = _phase5_state(mixed, device="meta", initialized=False, lr=0.2)
        path = root / f"meta-{fmt}"
        MegatronCheckpointer.save(
            path, source, data_accessor=factory, checkpoint_format=fmt
        )
        MegatronCheckpointer.load(path, target, data_accessor=factory)
        assert not source["model"].synced and not target["model"].synced
        assert len(requests) == 4
        for accessor, expected in requests[2:]:
            torch.testing.assert_close(accessor.storage, expected, atol=0, rtol=0)
        for child in _phase5_children(target):
            assert child.grad_scaler.scale.item() == 16
            _check_child_meta_slots(child.optimizer)


def _check_child_meta_slots(inner):
    for master in inner.param_groups[0]["params"]:
        _check_meta_slots(inner, master, True)


def _mutate_dense_replica(moe, name):
    with torch.no_grad():
        if name == "expert_bias":
            moe.router.expert_bias[0] += 1
        else:
            moe.shared_experts.shared_expert_gate.weight[0, 0] += 1


def _phase5_replicas(root, groups):
    from gdcp.adapters import _megatron_optimizer as adapter

    for unequal in (False, True):
        source = _phase5_state(groups, unequal_cuts=unequal)
        moe = source["model"].module.decoder.layers[1].mlp
        parameter = moe.experts.local_experts[0].linear_fc2.bias
        expert = _phase5_children(source)[1]
        if get_rank() == 0:
            expert._get_main_param_and_optimizer_states(parameter)["exp_avg"][0] += 1
        called = []
        original = adapter.StreamingMegatronOptimizerAccessor.replica_stream

        def replica_stream(self, names):
            called.append(names)
            return original(self, names)

        with (
            patch.object(
                adapter.StreamingMegatronOptimizerAccessor,
                "replica_stream",
                replica_stream,
            ),
            pytest.raises(
                ValueError, match=r"replica differs.*linear_fc2.bias.exp_avg"
            ),
        ):
            MegatronCheckpointer.save(root / f"etp-bias-{unequal}", source)
        assert bool(called) is unequal

    for name in ("expert_bias", "shared_expert_gate.weight"):
        source = _phase5_state(groups)
        moe = source["model"].module.decoder.layers[1].mlp
        if get_rank() == 0:
            _mutate_dense_replica(moe, name)
        with pytest.raises(
            ValueError, match=rf"Megatron model replica differs for .*{name}"
        ):
            MegatronCheckpointer.save(
                root / f"dense-replica-{name}", {"model": source["model"]}
            )
        barrier()

    source = _phase5_state(groups)
    moe = source["model"].module.decoder.layers[1].mlp
    if get_rank() == 0:
        moe.local_expert_indices.reverse()
    with pytest.raises(ValueError, match="ordered Megatron local_expert_indices"):
        MegatronCheckpointer.save(root / "reversed-expert-indices", source)
    if get_rank() == 0:
        moe.local_expert_indices.reverse()
    moe.config.num_moe_experts = 5
    with pytest.raises(ValueError, match="must partition global experts"):
        MegatronCheckpointer.save(root / "incomplete-expert-indices", source)


def _phase5_topology(groups, *, equal_membership):
    from gdcp.adapters import megatron
    from gdcp.state import RankContext
    from gdtensor_conn.coord import GlooCoordinator

    ctx = RankContext(get_rank(), get_world_size(), GlooCoordinator())
    state = _phase5_state(groups)
    wrapper = state["model"]
    topology = megatron._topology(ctx, [(wrapper, wrapper.module)], state["optimizer"])
    dense, expert, reports = megatron._stage_meshes(ctx, topology)
    assert (
        sorted(dense.values())
        == sorted(expert.values())
        == list(range(get_world_size()))
    )
    assert (topology.dp_cp_members == topology.edp_members) is equal_membership
    assert groups.dp_cp is not groups.expt_dp
    assert set(topology.dp_cp_members) & set(topology.edp_members)
    broken = list(reports)
    first = reports[0]
    broken[0] = replace(first, ep_members=first.ep_members[::-1])
    with (
        patch.object(megatron, "gather", return_value=broken),
        pytest.raises(ValueError, match="PP/EP/ETP/EDP grid"),
    ):
        megatron._stage_meshes(ctx, topology)


def _phase5_site_fault(
    root, adapter, stream, interleaved_fields, source, fmt, layout, site
):
    fired = False
    original = getattr(stream, site)

    def fail_next_round(self, *args):
        nonlocal fired
        original(self, *args)
        if get_rank() != 0 or self.event_pos != len(self.schedule):
            return None
        fired = True
        raise OSError(f"injected Phase 5 {site}")

    def fail_other(self, *args):
        nonlocal fired
        if get_rank() != 0 or fired or self._staging_domain != "expert":
            return original(self, *args)
        fired = True
        raise OSError(f"injected Phase 5 {site}")

    fail = fail_next_round if site == "_next_round" else fail_other

    with (
        patch.object(adapter, "_WINDOW_BUDGET", 64),
        patch.object(adapter.OptimizerState, "_fields", interleaved_fields),
        patch.object(stream, site, fail),
        pytest.raises(RuntimeError, match="injected Phase 5|another rank"),
    ):
        MegatronCheckpointer.save(
            root / f"fault-{fmt}-{layout}-{site}", source, checkpoint_format=fmt
        )
    assert fired == (get_rank() == 0)
    barrier()


def _phase5_zero_callback_fault(root, mixed, stream, fmt):
    path = root / f"no-callbacks-{fmt}"
    state = _phase5_state(mixed, empty_dense_stage=True)
    MegatronCheckpointer.save(path, state, checkpoint_format=fmt)
    original = stream._gdcp_drain

    def abort_empty(self):
        if get_rank() == 0:
            assert not self.fields and self._current == -1
            raise OSError("injected Phase 5 zero-callback rank")
        return original(self)

    with (
        patch.object(stream, "_gdcp_drain", abort_empty),
        pytest.raises(RuntimeError, match="zero-callback|another rank"),
    ):
        MegatronCheckpointer.load(path, _phase5_state(mixed, empty_dense_stage=True))
    barrier()


def _phase5_faults(root, overlapping, equal, mixed):
    from gdcp import hf
    from gdcp.adapters import _megatron_optimizer as adapter

    stream = adapter.StreamingMegatronOptimizerAccessor
    original_fields = adapter.OptimizerState._fields

    def interleaved_fields(state, schema, *, loading):
        fields = original_fields(state, schema, loading=loading)
        by_domain = [
            [key for key, info in fields.items() if info.domain == domain]
            for domain in ("dense", "expert")
        ]
        return {
            key: fields[key]
            for index in range(max(map(len, by_domain)))
            for keys in by_domain
            if index < len(keys)
            for key in (keys[index],)
        }

    for fmt, groups in product(("safetensors", "hf"), (overlapping, equal)):
        layout = "equal" if groups is equal else "overlap"
        source = _phase5_state(groups)
        path = root / f"fault-source-{fmt}-{layout}"
        with patch.object(adapter.OptimizerState, "_fields", interleaved_fields):
            MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
        for site in ("_input", "_unpack", "_next_round"):
            _phase5_site_fault(
                root, adapter, stream, interleaved_fields, source, fmt, layout, site
            )

        corrupted = _phase5_state(groups, detached=True)
        if get_rank() == 0:
            weight = (
                corrupted["model"]
                .module.decoder.layers[1]
                .mlp.experts.local_experts[0]
                .linear_fc1.weight
            )
            _phase5_children(corrupted)[1]._get_main_param_and_optimizer_states(weight)[
                "param"
            ][0] += 1
        bad_path = root / f"alias-{fmt}-{layout}"
        with patch.object(adapter.OptimizerState, "_fields", interleaved_fields):
            MegatronCheckpointer.save(bad_path, corrupted, checkpoint_format=fmt)
        target = _phase5_state(groups, offset=10, lr=0.2)
        before = [_phase4_snapshot(child) for child in _phase5_children(target)]
        with pytest.raises(
            ValueError if get_rank() == 0 else RuntimeError, match="FP32"
        ):
            MegatronCheckpointer.load(bad_path, target)
        for child, snapshot in zip(_phase5_children(target), before, strict=True):
            _check_phase4_snapshot(child, snapshot)
        barrier()

    for fmt in ("safetensors", "hf"):
        _phase5_zero_callback_fault(root, mixed, stream, fmt)

    original_activate = hf._CombinedAccessor._activate
    original_rows = hf._group_storage_rows

    def interleave_components(combined, table):
        combined, table = original_rows(combined, table)
        rows = list(
            zip(combined.table.named_d_tensors, table.named_d_tensors, strict=True)
        )
        model = [
            row for row in rows if not row[0].global_tensor_id.startswith("optimizer.")
        ]
        optimizer = [
            row for row in rows if row[0].global_tensor_id.startswith("optimizer.")
        ]
        ordered = optimizer[:4] + model + optimizer[4:]
        return replace(combined, table=type(table)([row[0] for row in ordered])), type(
            table
        )([row[1] for row in ordered])

    fired = False

    def fail_while_paused(self, accessor):
        nonlocal fired
        pausing = isinstance(self._active, stream) and not isinstance(accessor, stream)
        if get_rank() == 0 and pausing:
            self._pause_active()
            fired = True
            raise OSError("injected Phase 5 paused model I/O")
        return original_activate(self, accessor)

    with (
        patch.object(hf, "_group_storage_rows", interleave_components),
        patch.object(hf._CombinedAccessor, "_activate", fail_while_paused),
        pytest.raises(RuntimeError, match="paused model I/O|another rank"),
    ):
        MegatronCheckpointer.save(
            root / "paused-model-io", _phase5_state(overlapping), checkpoint_format="hf"
        )
    assert fired == (get_rank() == 0)


def phase5_gloo_worker(rank, root, world_size, mode):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=30)
    root = Path(root)
    init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    try:
        if mode == "roundtrip":
            equal = phase5_groups(1, 2, 1, 2, timeout)
            split = phase5_groups(1, 2, 2, 1, timeout)
            wider = phase5_groups(1, 1, 4, 1, timeout)
            mixed = phase5_groups(2, 1, 2, 1, timeout)
            full = phase5_groups(1, 1, 1, 1, timeout)
            _phase5_topology(split, equal_membership=True)
            _phase5_roundtrips(root, (equal, split, wider, mixed))
            _phase5_meta(root, (full, mixed))
        elif mode == "replicas":
            groups = phase5_groups(1, 2, 2, 2, timeout)
            _phase5_topology(groups, equal_membership=False)
            _phase5_replicas(root, groups)
        else:
            overlapping = phase5_groups(1, 1, 2, 1, timeout)
            equal = phase5_groups(1, 2, 2, 1, timeout)
            mixed = phase5_groups(2, 1, 2, 1, timeout)
            _phase5_faults(root, overlapping, equal, mixed)
        finish_gloo_work()
    finally:
        destroy_process_group()


def _phase6_step_child(child):
    if getattr(child, "is_stub_optimizer", False):
        return
    for master in child.model_by_master:
        master.grad = torch.full_like(master, 0.125)
    child.optimizer.step()
    for master, param in child.model_by_master.items():
        if master is not param:
            param.copy_(master)


@torch.no_grad()
def _phase6_step(state):
    if all(
        isinstance(child, DistributedOptimizer) for child in _phase5_children(state)
    ):
        _phase5_step(state)
        return
    for child in _phase5_children(state):
        _phase6_step_child(child)


def _phase6_check(actual, expected):
    def check_bits(given, wanted):
        assert given.shape == wanted.shape and given.dtype == wanted.dtype
        assert torch.equal(
            given.detach().reshape(-1).view(torch.uint8),
            wanted.detach().reshape(-1).view(torch.uint8),
        )

    actual_state = actual["model"].module.state_dict()
    for name, tensor in expected["model"].module.state_dict().items():
        check_bits(actual_state[name], tensor)
    for got, wanted in zip(
        _phase5_children(actual), _phase5_children(expected), strict=True
    ):
        if getattr(got, "is_stub_optimizer", False):
            assert wanted.is_stub_optimizer
            continue
        groups = got.optimizer.param_groups
        masters = [param for group in groups for param in group["params"]]
        reference = [
            param
            for group in wanted.optimizer.param_groups
            for param in group["params"]
        ]
        for master, other in zip(masters, reference, strict=True):
            check_bits(master, other)
        torch.testing.assert_close(
            got.optimizer.state_dict(), wanted.optimizer.state_dict(), rtol=0, atol=0
        )
        actual_scaler, expected_scaler = (
            getattr(child, "grad_scaler", None) for child in (got, wanted)
        )
        assert (actual_scaler is None) == (expected_scaler is None)
        if actual_scaler is not None:
            assert expected_scaler is not None
            check_bits(actual_scaler.scale, expected_scaler.scale)


def _phase6_roundtrips(root, a, b, *, precision=None, tied=False):
    for fmt, reverse in product(FORMATS, (False, True)):
        first, second = (b, a) if reverse else (a, b)
        source_group, source_options = first
        target_group, target_options = second
        options = {"phase6": True, "precision": precision, "tied": tied}
        source = _phase5_state(source_group, **options, **source_options)
        target = _phase5_state(
            target_group, **options, **target_options, offset=11, lr=0.2
        )
        expected = _phase5_state(target_group, **options, **target_options)
        path = root / f"{fmt}-{reverse}"
        MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
        MegatronCheckpointer.load(path, target)
        assert target["model"].synced == (
            target_options.get("kind", "distributed") == "distributed"
        )
        _phase6_check(target, expected)
        _phase6_step(target)
        _phase6_step(expected)
        _phase6_check(target, expected)
        if fmt == "hf":
            _phase6_step(source)
            source_next, target_next = path / "source-next", path / "target-next"
            MegatronCheckpointer.save(source_next, source, checkpoint_format="hf")
            MegatronCheckpointer.save(target_next, target, checkpoint_format="hf")
            _compare_hf_checkpoints(source_next, target_next)


def _phase6_instance_faults(root, groups):
    from gdcp.adapters import _megatron_optimizer as adapter
    from gdtensor.builder import Replicate

    options = {"instances": 2, "phase6": True}
    source = _phase5_state(groups, **options)
    rank = get_rank()
    dense = _phase5_children(source)[0]
    param = source["model"].module.decoder.layers[0].linear
    if get_rank(groups.dp_cp) // get_world_size(groups.intra_dp) == 1 and rank == 2:
        dense._get_main_param_and_optimizer_states(param)["exp_avg"].add_(1)
    with pytest.raises(ValueError, match="optimizer replica differs.*linear.exp_avg"):
        MegatronCheckpointer.save(root / "divergent", source)
    barrier()
    source = _phase5_state(groups, **options)
    path = root / "source"
    MegatronCheckpointer.save(path, source)
    original = adapter.StreamingMegatronOptimizerAccessor._input

    def fail(accessor, item, buffer):
        if rank == 0 and accessor.loading:
            raise OSError("injected instance-zero exchange error")
        return original(accessor, item, buffer)

    target = _phase5_state(groups, **options, offset=11, lr=0.2)
    with (
        patch.object(adapter.StreamingMegatronOptimizerAccessor, "_input", fail),
        pytest.raises(
            RuntimeError, match="instance-zero|another rank|FP32 main_param validation"
        ),
    ):
        MegatronCheckpointer.load(path, target)
    barrier()

    broken = _phase5_state(groups, **options)
    _phase5_children(broken)[0].data_parallel_group = groups.dp_cp
    with pytest.raises(ValueError, match="complete, ordered, contiguous"):
        MegatronCheckpointer.save(root / "invalid-partition", broken)
    barrier()

    original_component = adapter.OptimizerState._component

    def check_mesh(state, *args, **kwargs):
        component = original_component(state, *args, **kwargs)
        for named in component.table.named_d_tensors:
            assert len(named.d_tensor.mesh.shape) == 3
            assert named.d_tensor.mesh.shape[0] == 2
            assert type(named.d_tensor.placements[0]) is Replicate
        return component

    with patch.object(adapter.OptimizerState, "_component", check_mesh):
        MegatronCheckpointer.save(root / "instance-axis", source)


def _phase6_tied_layout(root, groups):
    from gdcp.adapters import _megatron_optimizer as adapter
    from gdtensor.builder import Replicate

    original = adapter.OptimizerState._component

    def check_mesh(state, *args, **kwargs):
        component = original(state, *args, **kwargs)
        name = "state.embedding.word_embeddings.weight.main_param"
        layout = next(
            entry.d_tensor
            for entry in component.table.named_d_tensors
            if entry.global_tensor_id == name
        )
        assert tuple(layout.mesh.shape) == (4, 1, 1)
        assert type(layout.placements[0]) is Replicate
        return component

    source = _phase5_state(groups, phase6=True, tied=True, instances=2)
    with patch.object(adapter.OptimizerState, "_component", check_mesh):
        MegatronCheckpointer.save(root / "tied-instance-axis", source)


def _phase6_alias_model(groups, kind, offset, lr):
    module = nn.Module()
    for name, dtype in (
        ("a_half", torch.float16),
        ("b_alias", torch.float32),
        ("middle_half", torch.float16),
        ("z_alias", torch.float32),
    ):
        param = cast(Any, nn.Parameter(values((4, 4), offset).to(dtype)))
        if name == "z_alias":
            param.tensor_model_parallel = True
            param.partition_dim = 0
            param.partition_stride = 1
        module.register_parameter(name, param)
    params = list(module.parameters())
    params.insert(2, nn.Parameter(torch.zeros(1), requires_grad=False))
    module.register_parameter("frozen", params[2])
    wrapper = DDP(module, groups)
    wrapper.ddp_config.use_distributed_optimizer = kind == "distributed"
    if kind == "distributed":
        child = DistributedOptimizer(
            [([param for param in params if param.requires_grad], {})],
            groups.dp,
            initialized=True,
            lr=lr,
            alias_fp32=False,
        )
    else:
        child = Float16OptimizerWithFloat16Params(
            [(params, {})],
            initialized=True,
            lr=lr,
            scaled=True,
        )
    return {"model": wrapper, "optimizer": SimpleNamespace(chained_optimizers=[child])}


def _phase6_alias_mismatch(root, groups, fmt, *, legacy):
    from gdcp.adapters import _megatron_optimizer as adapter

    source = _phase6_alias_model(groups, "distributed", 0, 0.01)
    if get_rank() == 0:
        child = _phase5_children(source)[0]
        alias = source["model"].module.get_parameter("z_alias")
        child._get_main_param_and_optimizer_states(alias)["param"][0] = -0.0
    path = root / f"{fmt}-{legacy}"
    _save_stream_fixture(path, source, fmt, legacy=legacy)

    target = _phase6_alias_model(groups, "mixed", 9, 0.2)
    child = _phase5_children(target)[0]
    inner = child.optimizer
    before = _phase4_snapshot(child)
    independent = {
        master: master.detach().clone()
        for master, param in child.model_by_master.items()
        if master is not param
    }
    order = list(inner.param_groups[0]["params"])
    original_vote = adapter.ReplicatedMegatronOptimizerAccessor._verify

    def check_spool(accessor):
        assert accessor._legacy_order == legacy
        assert bool(accessor._staged) == legacy
        original_vote(accessor)

    original_fields = adapter.OptimizerState._fields

    def legacy_fields(state, schema, *, loading):
        fields = original_fields(state, schema, loading=loading)
        return dict(sorted(fields.items()))

    # HF reads in target table order. Deliver the saved legacy order to
    # exercise the same interleaved ranges as the native formats.
    legacy_delivery = (
        patch.object(adapter.OptimizerState, "_fields", legacy_fields)
        if fmt == "hf" and legacy
        else nullcontext()
    )
    with (
        legacy_delivery,
        patch.object(adapter, "_WINDOW_BUDGET", 12),
        patch.object(
            adapter.ReplicatedMegatronOptimizerAccessor, "_verify", check_spool
        ),
        pytest.raises(
            (ValueError, RuntimeError),
            match="z_alias.*main_param disagree|FP32 main_param validation",
        ),
    ):
        MegatronCheckpointer.load(path, target)
    _check_phase4_snapshot(child, before)
    for master, previous in independent.items():
        torch.testing.assert_close(master, previous, rtol=0, atol=0)
    assert all(
        a is b for a, b in zip(order, inner.param_groups[0]["params"], strict=True)
    )
    torch.testing.assert_close(
        target["model"].module.state_dict(),
        source["model"].module.state_dict(),
        rtol=0,
        atol=0,
    )
    assert not torch.signbit(target["model"].module.get_parameter("z_alias")[0, 0])


class _OptimizerStub:
    is_stub_optimizer = True

    @property
    def optimizer(self):
        raise AssertionError("stub optimizer must not be accessed")


def _phase6_meta_case(root, mixed, reference, kind, fmt, options):
    source = _phase5_state(mixed, **options, device="meta")
    target = _phase5_state(mixed, **options, device="meta", lr=0.2, initialized=False)
    requests = []

    def factory(request):
        _check_meta_request(request)
        assert any(not ranges for ranges in request.ownership.values())
        expected = {
            key: _provider_values(request, key, tensor, reference)
            for key, tensor in request.tensors.items()
        }
        storage = (
            expected
            if request.mode == "save"
            else {key: torch.zeros_like(tensor) for key, tensor in expected.items()}
        )
        accessor = MemoryAccessor(request, storage)
        requests.append((accessor, expected))
        return accessor

    path = root / f"meta-{kind}-{fmt}"
    MegatronCheckpointer.save(
        path, source, data_accessor=factory, checkpoint_format=fmt
    )
    MegatronCheckpointer.load(path, target, data_accessor=factory)
    assert len(requests) == 4
    for accessor, expected in requests[2:]:
        torch.testing.assert_close(accessor.storage, expected, rtol=0, atol=0)
    for child in _phase5_children(target):
        for master in child.model_by_master:
            assert master.is_meta
            assert child.optimizer.state[master]["exp_avg"].shape == master.shape
            _check_meta_slots(child.optimizer, master, True)


def _phase6_meta_and_stubs(root, full, mixed):
    for kind, precision in (("fp32", None), ("mixed", torch.bfloat16)):
        options = {"phase6": True, "kind": kind, "precision": precision}
        reference = _phase5_state(full, **options)["model"].module.state_dict()
        for fmt in FORMATS:
            _phase6_meta_case(root, mixed, reference, kind, fmt, options)

    for stub in (False, True):
        options = {"phase6": True, "kind": "hybrid", "precision": torch.bfloat16}
        source = _phase5_state(mixed, **options)
        target = _phase5_state(mixed, **options, offset=11, lr=0.2)
        if stub and get_rank(mixed.pp) == 0:
            _phase5_children(source)[1] = _OptimizerStub()
            _phase5_children(target)[1] = _OptimizerStub()
        path = root / f"stub-{stub}"
        MegatronCheckpointer.save(path, source)
        MegatronCheckpointer.load(path, target)
        _phase6_check(target, source)


def _phase6_run_worker_mode(rank, root, timeout, mode):
    split = phase5_groups(1, 1, 2, 1, timeout)
    if mode in ("multi-inst", "wide-inst"):
        instances = phase5_groups(1, 1, 2, 1, timeout, instances=2)
        reshard = phase5_groups(1, 2, 1, 2, timeout)
        _phase6_roundtrips(
            root / "instances",
            (instances, {"instances": 2, "unequal_cuts": mode == "wide-inst"}),
            (reshard, {}),
            precision=torch.bfloat16,
        )
        if mode == "multi-inst":
            tied = phase5_groups(2, 1, 1, 1, timeout, instances=2)
            _phase6_roundtrips(
                root / "tied",
                (tied, {"instances": 2}),
                (tied, {}),
                tied=True,
            )
            _phase6_tied_layout(root, tied)
            _phase6_instance_faults(root, instances)
        return
    reshard = phase5_groups(1, 2, 2, 1, timeout)
    for kind, precision in (
        ("fp32", None),
        ("mixed", torch.bfloat16),
        ("mixed", torch.float16),
    ):
        _phase6_roundtrips(
            root / f"{kind}-{precision}",
            (split, {"kind": kind}),
            (reshard, {}),
            precision=precision,
        )
    alias_groups = parallel_groups(2, timeout=timeout)
    for fmt, legacy in product(FORMATS, (False, True)):
        _phase6_alias_mismatch(root, alias_groups, fmt, legacy=legacy)
        barrier()
    mixed = phase5_groups(2, 1, 2, 1, timeout)
    full = phase5_groups(1, 1, 1, 1, timeout)
    _phase6_meta_and_stubs(root, full, mixed)
    source = _phase5_state(split, phase6=True, kind="fp32")
    if rank == 3:
        next(iter(_phase5_children(source)[0].optimizer.state.values()))[
            "exp_avg"
        ].add_(1)
    with pytest.raises(ValueError, match="optimizer replica differs.*exp_avg"):
        MegatronCheckpointer.save(root / "replica", source)


def phase6_gloo_worker(rank, root, world_size, mode):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=30)
    root = Path(root)
    init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    try:
        _phase6_run_worker_mode(rank, root, timeout, mode)
        finish_gloo_work()
    finally:
        destroy_process_group()


class FusedAdam(torch.optim.Optimizer):
    """CPU stand-in with TE's raw optimizer state and group clock layout."""

    __module__ = "transformer_engine.pytorch.optimizers.fused_adam"

    def __init__(self, groups, *, precision=False, remainders=False):
        super().__init__(groups, {"bias_correction": True})
        self.adam_w_mode = 1
        self.capturable = False
        self.master_weights = precision
        self.master_weight_dtype = torch.float32
        self.store_param_remainders = remainders
        self.exp_avg_dtype = torch.bfloat16 if precision else torch.float32
        self.exp_avg_sq_dtype = self.exp_avg_dtype
        self.name_to_dtype_map = {
            "master_param": self.master_weight_dtype,
            "exp_avg": self.exp_avg_dtype,
            "exp_avg_sq": self.exp_avg_sq_dtype,
        }
        self._scales = {}

    def _initialize_state(
        self, param, state_name, zero_buffer, store_param_remainders=False
    ):
        assert param.device.type != "meta"
        dtype = self.name_to_dtype_map[state_name]
        allocate = torch.zeros_like if zero_buffer else torch.empty_like
        self.state[param][state_name] = allocate(
            param, dtype=torch.int16 if store_param_remainders else dtype
        )


class TEGroupedMLP(nn.Module):
    config: SimpleNamespace
    num_local_experts: int
    linear_fc1: "TEGroupedLinear"
    linear_fc2: "TEGroupedLinear"


class TEGroupedLinear(nn.Module):
    extra: torch.Tensor | io.BytesIO

    def __init__(self, count):
        super().__init__()
        self.num_gemms = count
        self.extra = torch.empty(0, dtype=torch.uint8)
        self.loaded_keys = None
        self.register_load_state_dict_pre_hook(self._merge)

    def get_extra_state(self):
        return self.extra

    def set_extra_state(self, state):
        self.extra = state

    def _split_extra_state(self, state):
        raw = (
            state.getvalue() if isinstance(state, io.BytesIO) else bytes(state.tolist())
        )
        pairs = [raw[i : i + 2] for i in range(0, len(raw), 2)]
        return (
            [io.BytesIO(pair) for pair in pairs]
            if isinstance(state, io.BytesIO)
            else [torch.tensor(list(pair), dtype=torch.uint8) for pair in pairs]
        )

    def _merge(self, module, state, prefix, *args):
        keys = [
            prefix + ("_extra_state" if i == 0 else f"_extra_state{i}")
            for i in range(self.num_gemms)
        ]
        self.loaded_keys = tuple(state)
        parts = [state.pop(key) for key in keys]
        if isinstance(parts[0], io.BytesIO):
            state[keys[0]] = io.BytesIO(b"".join(part.getvalue() for part in parts))
        else:
            state[keys[0]] = torch.cat(parts)


class _TEExtraState(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.extra = value

    def get_extra_state(self):
        return self.extra

    def set_extra_state(self, state):
        self.extra = state


def _phase7_no_unscale(*args):
    raise AssertionError("discovery requested unscaled optimizer state")


def _copy_grouped_linear_params(fc, original, field):
    for i, expert in enumerate(original):
        for slot, param in getattr(expert, field).named_parameters():
            setattr(fc, f"{slot}{i}", param)


def _phase7_convert_grouped_mlp(layer, groups, extra, expert_extra_replica):
    moe = layer.mlp
    original = moe.experts.local_experts
    indices = moe.local_expert_indices
    moe.experts = TEGroupedMLP()
    moe.experts.config = SimpleNamespace(gated_linear_unit=True)
    moe.experts.num_local_experts = len(indices)
    for field in ("linear_fc1", "linear_fc2"):
        fc = TEGroupedLinear(len(indices))
        _copy_grouped_linear_params(fc, original, field)
        if extra is not None:
            replica = get_rank(groups.expt_dp) if expert_extra_replica else 0
            raw = bytes(
                value
                for index in indices
                for value in (index + 1, len(field) + replica)
            )
            fc.extra = (
                io.BytesIO(raw)
                if extra == "bytesio"
                else torch.tensor(list(raw), dtype=torch.uint8)
            )
        setattr(moe.experts, field, fc)


def _phase7_init_te_slot(inner, main, name, native, initialized, clock, dummy):
    if not dummy and (not initialized or name.endswith(".norm")):
        return
    if clock is None and not dummy:
        slots = {
            "exp_avg": torch.zeros_like(main, dtype=inner.exp_avg_dtype),
            "exp_avg_sq": torch.zeros_like(main, dtype=inner.exp_avg_sq_dtype),
        }
    else:
        slots = {
            "exp_avg": main.detach().to(inner.exp_avg_dtype) + 1,
            "exp_avg_sq": main.detach().to(inner.exp_avg_sq_dtype) + 2,
        }
    if native is not None:
        dtype = (
            torch.int16 if native and main.dtype == torch.bfloat16 else torch.float32
        )
        slots["master_param"] = (main.detach().float() * 8 + 3).to(dtype)
        inner._scales[main] = {
            key: torch.full(
                [1], 3 if dummy else 1, dtype=torch.float32, device=main.device
            )
            for key in ("exp_avg", "exp_avg_sq")
        }
    inner.state[main] = slots


def _phase7_distributed_param_map(child, old, native):
    param_by_main = {}
    for param, (group, index) in child.model_param_group_index_map.items():
        main = old.param_groups[group]["params"][index]
        if native is not None:
            span = child.gbuf_ranges[0][torch.float32][0]["param_map"][param]["param"]
            main = param.detach().view(-1)[span.start : span.end]
            old.param_groups[group]["params"][index] = main
        param_by_main[main] = param
    child._get_main_param_and_optimizer_states = _phase7_no_unscale
    return param_by_main


def _phase7_init_group_slots(
    inner, group, param_by_main, names, native, initialized, clock, dummy
):
    if (clock is not None and group["params"]) or dummy:
        group["step"] = 91 if dummy else clock
    for main in group["params"]:
        if main not in param_by_main:
            assert not main.requires_grad
            continue
        _phase7_init_te_slot(
            inner,
            main,
            names[id(param_by_main[main])],
            native,
            initialized,
            clock,
            dummy,
        )


def _phase7_convert_child(child, names, kind, native, initialized, clock, dummy):
    old = child.optimizer
    param_by_main = (
        _phase7_distributed_param_map(child, old, native)
        if kind == "distributed"
        else child.model_by_master
    )
    child.config = SimpleNamespace(
        use_distributed_optimizer=kind == "distributed",
        use_precision_aware_optimizer=native is not None,
        use_precision_aware_optimizer_no_fp8_or_ds_fp8=native is not None,
        main_params_dtype=torch.float32,
    )
    if kind == "distributed":
        child.grad_scaler = None
    supported = ("params", "lr", "betas", "eps", "weight_decay", "is_expert_parallel")
    child.optimizer = inner = FusedAdam(
        [{key: group[key] for key in supported} for group in old.param_groups],
        precision=native is not None,
        remainders=native is True,
    )
    for group in inner.param_groups:
        _phase7_init_group_slots(
            inner, group, param_by_main, names, native, initialized, clock, dummy
        )


def _phase7_state(
    groups,
    *,
    grouped=True,
    native=None,
    initialized=True,
    clock=5,
    extra=None,
    extra_replica=None,
    expert_extra_replica=False,
    dummy=False,
    kind="distributed",
    **options,
):
    precision = torch.bfloat16 if native is not None or kind == "mixed" else None
    state = _phase5_state(
        groups,
        initialized=False,
        kind=kind,
        precision=precision,
        phase6=True,
        **options,
    )
    model = state["model"].module
    for layer in model.decoder.layers:
        if layer.layer_number == 1 and extra_replica is not None:
            layer.te = _TEExtraState(extra_replica)
        if layer.layer_number == 2 and grouped:
            _phase7_convert_grouped_mlp(layer, groups, extra, expert_extra_replica)
    names = {id(param): name for name, param in model.named_parameters()}
    for child in _phase5_children(state):
        _phase7_convert_child(child, names, kind, native, initialized, clock, dummy)
    return state


def _phase7_check_group(inner, wanted, group, ref_group, clock, forbidden):
    assert not forbidden.intersection(group)
    assert group.get("step") == clock
    assert group["lr"] == ref_group["lr"]
    for main, ref in zip(group["params"], ref_group["params"], strict=True):
        assert (main in inner.state) == (ref in wanted.state)
        assert (main in inner._scales) == (ref in wanted._scales)
        assert torch.equal(main, ref)
        for key, slot in wanted.state.get(ref, {}).items():
            actual = inner.state[main][key]
            assert actual.dtype == slot.dtype and torch.equal(
                actual.reshape(-1).view(torch.uint8),
                slot.reshape(-1).view(torch.uint8),
            )
        for scale in inner._scales.get(main, {}).values():
            assert torch.equal(scale, torch.ones_like(scale))


def _phase7_check(target, expected, clock):
    got = target["model"].module.state_dict()
    reference = expected["model"].module.state_dict()
    assert got.keys() == reference.keys()
    for name, value in got.items():
        if isinstance(value, io.BytesIO):
            assert value.getvalue() == reference[name].getvalue()
        else:
            assert torch.equal(
                value.reshape(-1).view(torch.uint8),
                reference[name].reshape(-1).view(torch.uint8),
            ), name
    forbidden = {
        "amsgrad",
        "fused",
        "foreach",
        "capturable",
        "maximize",
        "differentiable",
        "decoupled_weight_decay",
    }
    for child, before in zip(
        _phase5_children(target), _phase5_children(expected), strict=True
    ):
        inner, wanted = child.optimizer, before.optimizer
        for group, ref_group in zip(
            inner.param_groups, wanted.param_groups, strict=True
        ):
            _phase7_check_group(inner, wanted, group, ref_group, clock, forbidden)


def _phase7_check_grouped_load(path, layout, carrier, bias):
    target = _phase7_state(layout, offset=13, expert_bias=bias)
    MegatronCheckpointer.load(path, {"model": target["model"]})
    wanted = _phase7_state(layout, extra=carrier, expert_bias=bias)
    for layer in target["model"].module.decoder.layers:
        if layer.layer_number == 2:
            fc = layer.mlp.experts.linear_fc1
            assert fc.loaded_keys == tuple(
                "_extra_state" if i == 0 else f"_extra_state{i}"
                for i in range(fc.num_gemms)
            )
    actual = target["model"].module.state_dict()
    for name, value in wanted["model"].module.state_dict().items():
        if isinstance(value, io.BytesIO):
            assert actual[name].getvalue() == value.getvalue()
        else:
            assert torch.equal(actual[name], value), name


def _phase7_model_roundtrips(root, layouts):
    split, wider, merged, pipeline, changed_grid = layouts
    for index, fmt in enumerate(FORMATS):
        carrier = "bytesio" if index == 1 else "u8"
        bias = index != 1
        source = _phase7_state(split, extra=carrier, expert_bias=bias)
        path = root / f"model-{fmt}"
        MegatronCheckpointer.save(
            path, {"model": source["model"]}, checkpoint_format=fmt
        )
        for layout in (wider, merged):
            _phase7_check_grouped_load(path, layout, carrier, bias)

        plain = _phase7_state(merged, grouped=False, expert_bias=bias)
        empty_path = root / f"plain-{fmt}"
        MegatronCheckpointer.save(
            empty_path, {"model": plain["model"]}, checkpoint_format=fmt
        )
        target = _phase7_state(split, offset=17, expert_bias=bias)
        MegatronCheckpointer.load(empty_path, {"model": target["model"]})
        expected = _phase7_state(split, expert_bias=bias)["model"].module.state_dict()
        assert all(
            torch.equal(tensor, expected[name])
            for name, tensor in target["model"].module.state_dict().items()
        )

    sentinel = torch.tensor(
        [1 + get_rank(pipeline.tp), 7 + get_rank(pipeline.dp)], dtype=torch.uint8
    )
    payload = _phase7_state(pipeline, extra_replica=sentinel)
    path = root / "per-replica"
    MegatronCheckpointer.save(path, {"model": payload["model"]})
    moved = _phase7_state(
        pipeline, reverse_pipeline=True, offset=41, extra_replica=None
    )
    for layer in moved["model"].module.decoder.layers:
        if layer.layer_number == 1:
            layer.te = _TEExtraState(None)
    MegatronCheckpointer.load(path, {"model": moved["model"]})
    for layer in moved["model"].module.decoder.layers:
        if layer.layer_number == 1:
            assert torch.equal(layer.te.extra, sentinel)

    changed = _phase7_state(
        changed_grid, offset=51, extra_replica=torch.empty(0, dtype=torch.uint8)
    )
    before = [p.detach().clone() for p in changed["model"].parameters()]
    with pytest.raises(ValueError, match="replica grid differs"):
        MegatronCheckpointer.load(path, {"model": changed["model"]})
    assert all(
        torch.equal(p, old)
        for p, old in zip(changed["model"].parameters(), before, strict=True)
    )

    mixed = _phase7_state(
        split,
        extra_replica=sentinel
        if get_rank() == 0
        else torch.empty(0, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="empty and active TransformerEngine"):
        MegatronCheckpointer.save(root / "mixed-replicas", {"model": mixed["model"]})


def _phase7_expert_extra(root, source_groups, target_groups, changed_groups):
    options = {"extra": "bytesio", "expert_extra_replica": True}
    source = _phase7_state(source_groups, **options)
    path = root / "expert-extra"
    MegatronCheckpointer.save(path, {"model": source["model"]}, checkpoint_format="dcp")
    target = _phase7_state(target_groups, offset=11)
    MegatronCheckpointer.load(path, {"model": target["model"]})
    expected = _phase7_state(target_groups, **options)["model"].module.state_dict()
    for name, value in target["model"].module.state_dict().items():
        reference = expected[name]
        if isinstance(value, io.BytesIO):
            assert value.getvalue() == reference.getvalue()
        else:
            assert torch.equal(value, reference)
    changed = _phase7_state(changed_groups)
    with pytest.raises(ValueError, match="replica grid differs"):
        MegatronCheckpointer.load(path, {"model": changed["model"]})


def _phase7_standard_case(root, split, pipeline, merged, kind, fmt, clock):
    path = root / f"{kind}-{clock}"
    source = _phase7_state(split, kind=kind, clock=clock)
    target = _phase7_state(pipeline, kind=kind, offset=9, lr=0.2, dummy=True)
    MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
    MegatronCheckpointer.load(path, target)
    expected = _phase7_state(pipeline, kind=kind, clock=clock)
    _phase7_check(target, expected, clock)
    if kind == "distributed" and clock == 5:
        joined = _phase7_state(merged, offset=17, lr=0.2, dummy=True)
        MegatronCheckpointer.load(path, joined)
        assert len(_phase5_children(joined)) == 1
        _phase7_check(joined, _phase7_state(merged), clock)
        MegatronCheckpointer.save(root / "merged-child", joined, checkpoint_format="hf")
        MegatronCheckpointer.load(root / "merged-child", target)
        _phase7_check(target, expected, clock)


def _phase7_standard(root, split, pipeline, merged):
    for (kind, fmt), clock in product(
        zip(("distributed", "fp32", "mixed"), FORMATS, strict=True), (None, 5)
    ):
        _phase7_standard_case(root, split, pipeline, merged, kind, fmt, clock)
    bad = _phase7_state(split)
    if get_rank() == 0:
        _phase5_children(bad)[0].optimizer.param_groups[0]["step"] = 6
    with pytest.raises(ValueError, match="conflicting active clocks"):
        MegatronCheckpointer.save(root / "bad-clock", bad)


def _phase7_precision_case(root, split, wider, pipeline, remainders, fmt):
    # A dense-only PP rank with no trainable tensors must still finish the plan.
    options = {"native": remainders, "empty_dense_stage": fmt == "dcp"}
    source = _phase7_state(split, **options)
    layout = pipeline if fmt == "dcp" else wider
    target = _phase7_state(
        layout,
        offset=23,
        lr=0.2,
        dummy=fmt != "hf",
        initialized=False,
        **options,
    )
    path = root / f"precision-{remainders}-{fmt}"
    MegatronCheckpointer.save(path, source, checkpoint_format=fmt)
    MegatronCheckpointer.load(path, target)
    _phase7_check(target, _phase7_state(layout, **options), 5)
    wrong = _phase7_state(
        layout,
        native=not remainders,
        empty_dense_stage=fmt == "dcp",
        offset=43,
        dummy=True,
    )
    before = [p.detach().clone() for p in wrong["model"].parameters()]
    with pytest.raises(ValueError, match="incompatible saved optimizer encoding"):
        MegatronCheckpointer.load(path, wrong)
    assert all(
        torch.equal(p, expected)
        for p, expected in zip(wrong["model"].parameters(), before, strict=True)
    )


def _phase7_pack_reference(request, reference):
    expected = {}
    for key, placeholder in request.tensors.items():
        full = reference[
            f"optimizer.{key}" if request.component == "optimizer" else key
        ]
        assert full.dtype == placeholder.dtype
        flat = full.reshape(-1).view(torch.uint8)
        packed = torch.empty_like(placeholder, device="cpu")
        raw = packed.reshape(-1).view(torch.uint8)
        offset = 0
        for start, end in request.ownership[key]:
            count = end - start
            raw[offset : offset + count].copy_(flat[start:end])
            offset += count
        expected[key] = packed
    return expected


def _phase7_precision_meta_case(root, split, pipeline, reference, fmt):
    reads = []

    def factory(request):
        _check_meta_request(request)
        expected = _phase7_pack_reference(request, reference)
        accessor = MemoryAccessor(
            request,
            expected
            if request.mode == "save"
            else {key: torch.zeros_like(value) for key, value in expected.items()},
        )
        if request.mode == "load":
            reads.append((accessor, expected))
        return accessor

    source = _phase7_state(split, native=True, device="meta")
    target = _phase7_state(pipeline, native=True, device="meta", initialized=False)
    path = root / f"meta-{fmt}"
    MegatronCheckpointer.save(
        path, source, checkpoint_format=fmt, data_accessor=factory
    )
    MegatronCheckpointer.load(path, target, data_accessor=factory)
    assert len(reads) == 2
    for accessor, expected in reads:
        assert all(
            torch.equal(
                value.reshape(-1).view(torch.uint8),
                expected[key].reshape(-1).view(torch.uint8),
            )
            for key, value in accessor.storage.items()
        )
    for child in _phase5_children(target):
        assert child.optimizer.param_groups[0]["step"] == 5
        for slots in child.optimizer.state.values():
            assert all(tensor.device.type == "meta" for tensor in slots.values())


def _phase7_precision(root, split, wider, pipeline):
    from gdcp.adapters import _megatron_optimizer as adapter

    original_exchange = adapter.StreamingMegatronOptimizerAccessor._exchange
    seen = set()

    def exchange(stream, window, canonical):
        original_exchange(stream, window, canonical)
        size = canonical.numel() * canonical.element_size()
        scratch = sum(
            t.numel() * t.element_size()
            for t in (stream._send, stream._receive)
            if t is not None
        )
        assert scratch <= 2 * adapter._WINDOW_BUDGET
        if size > adapter._WINDOW_BUDGET:
            assert len(window.keys) == 1 and window.rounds > 1
        assert all(stream.fields[key].dtype == canonical.dtype for key in window.keys)
        seen.add(canonical.dtype)

    with (
        patch.object(adapter, "_WINDOW_BUDGET", 32),
        patch.object(adapter.StreamingMegatronOptimizerAccessor, "_exchange", exchange),
    ):
        for remainders, fmt in product((False, True), FORMATS):
            _phase7_precision_case(root, split, wider, pipeline, remainders, fmt)
    assert seen == {torch.bfloat16, torch.float32, torch.int16}

    from safetensors.torch import load_file

    reference = load_file(root / "precision-True-hf" / "model.safetensors")
    for fmt in FORMATS:
        _phase7_precision_meta_case(root, split, pipeline, reference, fmt)


def _phase7_faults(root, split):
    from gdcp.adapters import _megatron_optimizer as opt_adapter
    from gdcp.adapters import megatron as model_adapter

    # Astra P0-1: failing byte-view prep in _exchange_round must abort cleanly
    # before peers enter all_to_all_single.
    source = _phase7_state(split, native=True)
    original_round_peers = opt_adapter._round_peers
    triggered = [False]

    def failing_view(self, *args, **kwargs):
        if get_rank() == 0 and not triggered[0] and args == (torch.uint8,):
            triggered[0] = True
            raise MemoryError("injected byte-view OOM")
        return original_view(self, *args, **kwargs)

    original_view = torch.Tensor.view
    # Trigger failure only inside _exchange_round via a narrow patch on _round_peers
    # returning a bad receiver or via patching Tensor.view during save.
    with (
        patch.object(opt_adapter, "_round_peers", original_round_peers),
        patch.object(torch.Tensor, "view", failing_view),
        pytest.raises((MemoryError, RuntimeError)),
    ):
        MegatronCheckpointer.save(
            root / "fault-byte-view", source, checkpoint_format="hf"
        )

    # Astra P0-2: rank-local failure inside _encode_extra_objects must stay
    # inside a collective boundary without shifting subsequent optimizer votes.
    active = _phase7_state(split, extra="u8", native=True)
    original_encode = model_adapter._encode_extra_objects

    def failing_encode(*args, **kwargs):
        if get_rank() == 0:
            raise MemoryError("injected extra encoding OOM")
        return original_encode(*args, **kwargs)

    with (
        patch.object(model_adapter, "_encode_extra_objects", failing_encode),
        pytest.raises((MemoryError, RuntimeError)),
    ):
        MegatronCheckpointer.save(
            root / "fault-extra-encode", active, checkpoint_format="hf"
        )
    # Confirm subsequent healthy save+load still succeeds cleanly on all ranks.
    MegatronCheckpointer.save(root / "fault-recovery", active, checkpoint_format="hf")


def _phase7_run_worker_mode(root, timeout, mode):
    split = phase5_groups(1, 2, 2, 2, timeout)
    pipeline = phase5_groups(2, 1, 2, 1, timeout)
    if mode == "standard":
        merged = phase5_groups(1, 2, 1, 2, timeout)
        _phase7_standard(root, split, pipeline, merged)
        return
    wider = phase5_groups(1, 1, 4, 1, timeout)
    if mode == "precision":
        _phase7_precision(root, split, wider, pipeline)
        _phase7_faults(root, split)
        return
    merged = phase5_groups(1, 2, 1, 2, timeout)
    changed = phase5_groups(2, 2, 1, 2, timeout)
    _phase7_model_roundtrips(root, (split, wider, merged, pipeline, changed))
    _phase7_expert_extra(
        root,
        phase5_groups(1, 1, 2, 1, timeout),
        phase5_groups(2, 1, 1, 1, timeout),
        wider,
    )


def phase7_gloo_worker(rank, root, world_size, mode):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=45)
    root = Path(root)
    init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    try:
        with patch.dict(
            sys.modules,
            {
                "transformer_engine.pytorch.optimizers": SimpleNamespace(
                    FusedAdam=FusedAdam
                )
            },
        ):
            _phase7_run_worker_mode(root, timeout, mode)
        finish_gloo_work()
    finally:
        destroy_process_group()


_VOCAB_KEYS = {
    "embedding.word_embeddings.weight",
    "output_layer.weight",
    "output_layer.bias",
}


def _vocab_worker_state(groups, family, *, padded=None, tied=False, **options):
    tp = get_world_size(groups.tp)
    padded = padded or (128 if tp == 4 else 64)
    common = dict(padded_vocab=padded, tied=tied, **options)
    if family == "te":
        return _phase7_state(groups, native=True, grouped=False, **common)
    return _phase5_state(
        groups,
        phase6=True,
        kind={"distributed": "distributed", "fp32": "fp32", "mixed": "mixed"}[family],
        precision=torch.bfloat16 if family == "mixed" else None,
        **common,
    )


def _vocab_child_entries(child, inner):
    if not hasattr(child, "model_param_group_index_map"):
        return [(param, main, 0) for main, param in child.model_by_master.items()]
    entries = []
    for param, (group, index) in child.model_param_group_index_map.items():
        main = inner.param_groups[group]["params"][index]
        span = child.gbuf_ranges[0][torch.float32][0]["param_map"][param]["param"]
        entries.append((param, main, span.start))
    return entries


def _vocab_worker_tensors(state):
    model = state["model"].module
    params = {param: name for name, param in model.named_parameters()}
    yield from ((name, 0, value) for name, value in model.state_dict().items())
    for child in _phase5_children(state):
        inner = child.optimizer
        for param, main, start in _vocab_child_entries(child, inner):
            name = params[param]
            yield name, start, main
            yield from (
                (name, start, value)
                for field, value in inner.state.get(main, {}).items()
                if field != "step"
            )


def _vocab_live_check(reference, target, groups, rows):
    tp_rank = get_rank(groups.tp)
    expected = list(_vocab_worker_tensors(reference))
    actual = list(_vocab_worker_tensors(target))
    assert len(expected) == len(actual)
    model = target["model"].module
    for (name, start, wanted), (key, offset, result) in zip(
        expected, actual, strict=True
    ):
        assert (name, start) == (key, offset)
        wanted = wanted.detach().clone()
        if name in _VOCAB_KEYS:
            param = model.get_parameter(name)
            width = param[0].numel()
            valid = (rows - tp_rank * param.shape[0]) * width - start
            wanted.view(-1)[max(0, valid) :].zero_()
        assert torch.equal(
            wanted.view(-1).view(torch.uint8),
            result.detach().view(-1).view(torch.uint8),
        ), name
    for before, after in zip(
        _phase5_children(reference), _phase5_children(target), strict=True
    ):
        for original, restored in zip(
            before.optimizer.param_groups, after.optimizer.param_groups, strict=True
        ):
            assert {k: v for k, v in original.items() if k != "params"} == {
                k: v for k, v in restored.items() if k != "params"
            }
        assert all(
            torch.equal(original["step"], restored["step"])
            for original, restored in zip(
                before.optimizer.state.values(),
                after.optimizer.state.values(),
                strict=True,
            )
            if "step" in original
        )


def _vocab_roundtrip(root, fmt, layouts, family, *, tied=False, rows=53):
    first = None
    previous = None
    for index, (groups, instances) in enumerate(layouts):
        state = _vocab_worker_state(groups, family, tied=tied, instances=instances)
        if previous is not None:
            target = _vocab_worker_state(
                groups, family, tied=tied, instances=instances, offset=200, lr=0.2
            )
            MegatronCheckpointer.load(previous, target, unpadded_vocab_size=rows)
            _vocab_live_check(state, target, groups, rows)
            state = target
        previous = root / f"{fmt}-{family}-{tied}-{index}"
        MegatronCheckpointer.save(
            previous, state, checkpoint_format=fmt, unpadded_vocab_size=rows
        )
        if fmt == "hf" and first is None:
            first = previous
        elif fmt == "hf":
            _compare_hf_checkpoints(first, previous)


def _vocab_external_tensor(key, tensor, live, tp_rank, rows):
    if key not in _VOCAB_KEYS:
        return tensor
    assert tensor.is_meta
    assert tensor.shape == (int(tp_rank < rows), *live[key].shape[1:])
    return values((rows, *live[key].shape[1:]), len(key))[
        min(rows, tp_rank) : min(rows, tp_rank + 1)
    ].to(tensor.dtype)


def _vocab_external(root, fmt, groups):
    rows = 2
    tp_rank = get_rank(groups.tp)
    state = _vocab_worker_state(groups, "distributed", padded=128)
    state.pop("optimizer")
    live = {
        key: value.clone() for key, value in state["model"].module.state_dict().items()
    }
    requests = []

    def factory(request):
        storage = {}
        for key, tensor in request.tensors.items():
            expected = _vocab_external_tensor(key, tensor, live, tp_rank, rows)
            storage[key] = (
                expected.clone()
                if request.mode == "save"
                else torch.empty_like(expected, device="cpu")
            )
        requests.append(storage)
        return MemoryAccessor(request, storage)

    path = root / f"external-{fmt}"
    MegatronCheckpointer.save(
        path,
        state,
        checkpoint_format=fmt,
        unpadded_vocab_size=rows,
        data_accessor=factory,
    )
    MegatronCheckpointer.load(
        path, state, unpadded_vocab_size=rows, data_accessor=factory
    )
    torch.testing.assert_close(requests[0], requests[1], rtol=0, atol=0)
    torch.testing.assert_close(live, state["model"].module.state_dict(), rtol=0, atol=0)


def _vocab_external_opt_buffer(request, key, tensor, tp_rank, rows):
    if request.component == "optimizer":
        name = key.removeprefix("state.").rsplit(".", 1)[0]
        if name in _VOCAB_KEYS:
            width = 1 if name.endswith(".bias") else 4
            assert tensor.shape == (width * int(tp_rank < rows),)
    buffer = torch.empty_like(tensor, device="cpu")
    if request.mode != "save":
        return buffer
    flat = buffer.view(-1).view(torch.uint8)
    for start, end in request.ownership[key]:
        offset = request.local_offset(key, start, end - start)
        flat[offset : offset + end - start].copy_(
            torch.arange(start, end).remainder(251).to(torch.uint8)
        )
    return buffer


def _vocab_external_optimizer(root, fmt, groups):
    rows = 2
    tp_rank = get_rank(groups.tp)
    state = _vocab_worker_state(groups, "distributed", padded=128, device="meta")
    saved = {}

    def factory(request):
        _check_meta_request(request)
        storage = {
            key: _vocab_external_opt_buffer(request, key, tensor, tp_rank, rows)
            for key, tensor in request.tensors.items()
        }
        saved[request.mode, request.component] = storage
        return MemoryAccessor(request, storage)

    options: dict[str, Any] = {"unpadded_vocab_size": rows, "data_accessor": factory}
    path = root / f"external-optimizer-{fmt}"
    MegatronCheckpointer.save(path, state, checkpoint_format=fmt, **options)
    MegatronCheckpointer.load(path, state, **options)
    for component in ("model", "optimizer"):
        before, after = saved["save", component], saved["load", component]
        for key, buffer in before.items():
            assert torch.equal(
                buffer.view(-1).view(torch.uint8), after[key].view(-1).view(torch.uint8)
            ), key


def _perturb_vocab_padding(state, model, key, groups, rows):
    for name, start, tensor in _vocab_worker_tensors(state):
        if name != key:
            continue
        param = model.get_parameter(name)
        valid = (rows - get_rank(groups.tp) * param.shape[0]) * param[0].numel() - start
        tensor.view(-1)[max(0, valid) :].add_(get_rank() * 123)


def _perturb_vocab_valid_row(state, model, key, field):
    parameter = model.get_parameter(key)
    if field == "model":
        parameter.view(-1)[0].add_(1)
        return
    fields = _local_optimizer_fields(state["optimizer"], parameter)
    assert fields is not None
    fields[field][0].add_(1)


def _vocab_divergence(root, groups, *, tied, field, instances=1):
    state = _vocab_worker_state(
        groups, "distributed", tied=tied, detached=True, instances=instances
    )
    model = state["model"].module
    key = "output_layer.weight" if tied else "embedding.word_embeddings.weight"
    rows = 53
    with torch.no_grad():
        _perturb_vocab_padding(state, model, key, groups, rows)
    MegatronCheckpointer.save(
        root / f"padding-{tied}-{field}", state, unpadded_vocab_size=rows
    )
    if get_rank() == (get_world_size() - 1 if tied else 1):
        with torch.no_grad():
            _perturb_vocab_valid_row(state, model, key, field)
    with pytest.raises(ValueError, match="replica"):
        MegatronCheckpointer.save(
            root / f"valid-{tied}-{field}", state, unpadded_vocab_size=rows
        )


def _vocab_hf_alias_mismatch(root, groups):
    from gdcp import hf
    from gdcp.adapters import _megatron_optimizer as optimizer

    options = {"unpadded_vocab_size": 53}
    good = _vocab_worker_state(groups, "fp32")
    path = root / "alias-hf"
    MegatronCheckpointer.save(path, good, checkpoint_format="hf", **options)
    original_combined = hf._combined

    def interleaved(*args, **kwargs):
        combined, objects = original_combined(*args, **kwargs)
        entries = combined.table.named_d_tensors
        opt = [
            entry
            for entry in entries
            if entry.global_tensor_id.startswith("optimizer.")
        ]
        model = [
            entry
            for entry in entries
            if not entry.global_tensor_id.startswith("optimizer.")
        ]
        return replace(
            combined, table=type(combined.table)(opt[:2] + model + opt[2:])
        ), objects

    def load(target):
        # Flush an optimizer alias window before the first model write.
        with (
            patch.object(hf, "_combined", interleaved),
            patch.object(optimizer, "_WINDOW_BUDGET", 32),
        ):
            MegatronCheckpointer.load(path, target, **options)

    target = _vocab_worker_state(groups, "fp32", offset=200, lr=0.2)
    load(target)
    _vocab_live_check(good, target, groups, 53)

    if get_rank() == 0:
        header = hf.read_headers(path)[
            "optimizer.state.embedding.word_embeddings.weight.main_param"
        ]
        filename = path / header["file"]
        with filename.open("r+b") as stream:
            stream.seek(header["offset"] + 3)
            byte = stream.read(1)
            stream.seek(-1, 1)
            stream.write(bytes([byte[0] ^ 128]))
    barrier()
    target = _vocab_worker_state(groups, "fp32", offset=200, lr=0.2)
    before = [tensor.detach().clone() for _, _, tensor in _vocab_worker_tensors(target)]
    child = _phase5_children(target)[0]
    with pytest.raises((ValueError, RuntimeError), match="main_param"):
        load(target)
    assert child.optimizer.param_groups[0]["lr"] == 0.2
    for original, (_, _, result) in zip(
        before, _vocab_worker_tensors(target), strict=True
    ):
        assert torch.equal(original, result)


def _vocab_transfer_fault_scope(
    root, groups, state, optimizer, original, options, scope
):
    path = root / f"healthy-{scope}"

    def fail(transport, batch, source, send, receive):
        key = batch[0].key
        hit = (
            scope == "optimizer"
            and key.startswith("state.")
            and ".word_embeddings." in key
        ) or (scope == "model" and key in _VOCAB_KEYS)
        if get_rank() == 1 and hit:
            raise RuntimeError("injected vocabulary exchange packing failure")
        return original(transport, batch, source, send, receive)

    pattern = "vocabulary exchange|vocabulary model exchange|streaming|failed"
    with (
        patch.object(optimizer, "_pack_exchange", fail),
        pytest.raises(RuntimeError, match=pattern),
    ):
        MegatronCheckpointer.save(root / f"failed-{scope}", state, **options)
    MegatronCheckpointer.save(path, state, **options)
    target = _vocab_worker_state(groups, "distributed", offset=200, lr=0.2)
    with (
        patch.object(optimizer, "_pack_exchange", fail),
        pytest.raises(RuntimeError, match=pattern),
    ):
        MegatronCheckpointer.load(path, target, **options)
    MegatronCheckpointer.load(path, target, **options)
    _vocab_live_check(state, target, groups, 53)


def _vocab_transfer_faults(root, groups):
    from gdcp.adapters import _megatron_optimizer as optimizer

    options = {"unpadded_vocab_size": 53}
    state = _vocab_worker_state(groups, "distributed")
    original = optimizer._pack_exchange
    with patch.object(optimizer, "_WINDOW_BUDGET", 32):
        for scope in ("model", "optimizer"):
            _vocab_transfer_fault_scope(
                root, groups, state, optimizer, original, options, scope
            )


def _vocab_subgroup(root, timeout):
    # The excluded ranks take no part in the vocabulary exchange.
    members = [0, 2]
    checkpoint_group = new_group(members, timeout=timeout)
    local = None
    for rank in members:
        group = new_group([rank], timeout=timeout)
        if rank == get_rank():
            local = group
    if local is not None:
        source_groups = SimpleNamespace(
            pp=local,
            tp=checkpoint_group,
            dp=local,
            dp_cp=local,
            ep=local,
            expt_tp=checkpoint_group,
            expt_dp=local,
        )
        target_groups = SimpleNamespace(
            pp=local,
            tp=local,
            dp=checkpoint_group,
            dp_cp=checkpoint_group,
            ep=local,
            expt_tp=local,
            expt_dp=checkpoint_group,
        )
        path = root / "vocab-subgroup"
        options: dict[str, Any] = {
            "process_group": checkpoint_group,
            "unpadded_vocab_size": 53,
        }
        source = _vocab_worker_state(source_groups, "distributed", padded=128)
        expected = _vocab_worker_state(target_groups, "distributed")
        target = _vocab_worker_state(target_groups, "distributed", offset=200, lr=0.2)
        MegatronCheckpointer.save(path, source, **options)
        MegatronCheckpointer.load(path, target, **options)
        _vocab_live_check(expected, target, target_groups, 53)
    barrier()


def _phase4b_run_layouts(root, timeout, tp2, tp4, tp1):
    k2 = phase5_groups(1, 1, 1, 1, timeout, instances=2)
    pp2 = phase5_groups(2, 2, 1, 2, timeout)
    pp2dp2 = phase5_groups(2, 1, 1, 1, timeout)
    pp4 = phase5_groups(4, 1, 1, 1, timeout)
    ep2 = phase5_groups(1, 2, 2, 2, timeout)
    ep2tp1 = phase5_groups(1, 1, 2, 1, timeout)
    _vocab_divergence(root, tp2, tied=False, field="model")
    _vocab_divergence(root, pp2, tied=True, field="exp_avg")
    _vocab_divergence(root, k2, tied=False, field="exp_avg", instances=2)
    small = root / "small-vocab"
    small.mkdir(exist_ok=True)
    _vocab_roundtrip(small, "hf", [(tp2, 1), (tp4, 1), (tp1, 1)], "distributed", rows=2)
    specs = (
        ([(tp2, 1), (tp4, 1), (tp1, 1), (tp2, 1)], False),
        ([(pp2, 1), (pp2dp2, 1), (pp4, 1), (pp2, 1)], True),
        ([(k2, 2), (tp2, 1), (k2, 2)], False),
        ([(ep2, 1), (ep2tp1, 1), (ep2, 1)], False),
    )
    for fmt in FORMATS:
        for i, (layouts, tied) in enumerate(specs):
            path = root / str(i)
            path.mkdir(exist_ok=True)
            _vocab_roundtrip(path, fmt, layouts, "distributed", tied=tied)
        _vocab_external(root, fmt, tp4)
        _vocab_external_optimizer(root, fmt, tp4)


def _phase4b_run_worker_mode(rank, root, timeout, mode):
    tp2 = phase5_groups(1, 2, 1, 2, timeout)
    tp4 = phase5_groups(1, 4, 1, 4, timeout)
    tp1 = phase5_groups(1, 1, 1, 1, timeout)
    if mode == "faults":
        state = _vocab_worker_state(tp2, "distributed")
        with pytest.raises(ValueError, match="ranks disagree.*unpadded_vocab_size"):
            MegatronCheckpointer.save(
                root / "divergent", state, unpadded_vocab_size=53 + rank
            )
        middle = phase5_groups(4, 1, 1, 1, timeout)
        state = _vocab_worker_state(middle, "distributed", tied=True)
        with pytest.raises(ValueError, match="ranks disagree.*unpadded_vocab_size"):
            MegatronCheckpointer.save(
                root / "divergent-middle",
                state,
                unpadded_vocab_size=52 if rank == 1 else 53,
            )
        _vocab_transfer_faults(root, tp4)
        _vocab_hf_alias_mismatch(root, tp4)
        _vocab_subgroup(root, timeout)
        return
    if mode == "layouts":
        _phase4b_run_layouts(root, timeout, tp2, tp4, tp1)
        return
    with patch.dict(
        sys.modules,
        {"transformer_engine.pytorch.optimizers": SimpleNamespace(FusedAdam=FusedAdam)},
    ):
        for fmt, family in product(FORMATS, ("fp32", "mixed", "te")):
            _vocab_roundtrip(root, fmt, [(tp2, 1), (tp4, 1), (tp1, 1)], family)


def phase4b_gloo_worker(rank, root, world_size, mode):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=40)
    root = Path(root)
    init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    try:
        _phase4b_run_worker_mode(rank, root, timeout, mode)
        finish_gloo_work()
    finally:
        destroy_process_group()


def _checkpoint_core_attention():
    local = import_module(
        "megatron.core.transformer.dot_product_attention"
    ).DotProductAttention

    def checkpoint_attention(*, config, **kwargs):
        return local(config=replace(config, context_parallel_size=1), **kwargs)

    return checkpoint_attention


def _real_forward_step(mask, data, model):
    batch = next(data)
    output = model(batch, batch, mask, labels=(batch + 1))

    def loss(tensor):
        value = tensor.mean()
        return value, {"loss": value.detach()}

    return output, loss


def _real_destroy_extra_pgs(initial_pgs):
    for pg in list(c10d._world.pg_map):
        if pg not in initial_pgs:
            destroy_process_group(pg)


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
    initial_pgs = set(c10d._world.pg_map)

    def topology(tp, *, pp=1, cp=1, vpp=None):
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            virtual_pipeline_model_parallel_size=vpp,
            context_parallel_size=cp,
            expert_tensor_parallel_size=1,
            create_gloo_process_groups=False,
        )
        model_parallel_cuda_manual_seed(425)

    def reset_topology():
        import gc

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        barrier()
        parallel_state.destroy_model_parallel()
        _real_destroy_extra_pgs(initial_pgs)

    def make(tp, lr, query_groups, *, fp16=False, pp=1, cp=1, vpp=None, layers=1):
        seed = 425 if lr == 0.001 else 913
        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        dtype = torch.float16 if fp16 else torch.bfloat16
        config = TransformerConfig(
            num_layers=layers,
            hidden_size=32,
            pipeline_model_parallel_size=pp,
            virtual_pipeline_model_parallel_size=vpp,
            context_parallel_size=cp,
            pipeline_dtype=dtype,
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
        rank = parallel_state.get_pipeline_model_parallel_rank()

        def make_chunk(v):
            spec = get_gpt_layer_local_spec(normalization="RMSNorm")
            # This checkpoint comparison does not run attention at CP > 1.
            # Keep local linears and a state-free core without requiring TE.
            attn = spec.submodules.self_attention.submodules
            attn.core_attention = (
                _checkpoint_core_attention() if cp > 1 else attn.core_attention
            )
            inner = GPTModel(
                config,
                spec,
                vocab_size=64,
                max_sequence_length=8,
                share_embeddings_and_output_weights=True,
                pre_process=rank == 0 and v == 0,
                post_process=rank == pp - 1 and v == (vpp or 1) - 1,
                vp_stage=v if vpp else None,
            ).to(device=device)
            return ddp.DistributedDataParallel(
                config,
                ddp.DistributedDataParallelConfig(
                    use_distributed_optimizer=True, grad_reduce_in_fp32=True
                ),
                Float16Module(config, inner),
            )

        chunks = [make_chunk(v) for v in range(vpp or 1)]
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
            chunks,
            use_gloo_process_groups=False,
        )
        return {"model": chunks if vpp else chunks[0], "optimizer": opt}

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
        chunks = _phase4_chunks(state)
        if len(chunks) == 1:
            return dict(chunks[0].module.module.named_parameters())
        return {
            f"{i}.{name}": param
            for i, chunk in enumerate(chunks)
            for name, param in chunk.module.module.named_parameters()
        }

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
        def buffers():
            return [
                (buffer.param_data.data_ptr(), buffer.grad_data.data_ptr())
                for chunk in _phase4_chunks(target)
                for buffer in chunk.buffers
            ]

        pointers = {key: param.data_ptr() for key, param in parameters(target).items()}
        buffer_pointers = buffers()
        MegatronCheckpointer.load(path, target)
        assert pointers == {
            key: param.data_ptr() for key, param in parameters(target).items()
        }
        assert buffer_pointers and buffer_pointers == buffers()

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
            tensors = read_manifest(path).storage_view["model"]["d_tensor_table"][
                "named_d_tensors"
            ]
            shape = next(
                entry["d_tensor"]["naive"]["global_tensor_meta"]["global_shape"]
                for entry in tensors
                if entry["global_tensor_id"] == embedding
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
        reset_topology()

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
        reset_topology()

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
        reset_topology()

    def check_original_layout(target, initial_params, initial_states):
        torch.testing.assert_close(parameters(target), initial_params, atol=0, rtol=0)
        torch.testing.assert_close(main_states(target), initial_states, atol=0, rtol=0)

    def roundtrip_target(
        checkpoint, tp, source_tp, query_groups, initial_params, initial_states, loss
    ):
        topology(tp)
        target = make(tp, 0.05, query_groups)
        load_preserving_buffers(checkpoint / "first", target)
        if tp == source_tp:
            check_original_layout(target, initial_params, initial_states)
        roundtrip_path = checkpoint / f"tp{tp}"
        MegatronCheckpointer.save(roundtrip_path, target, checkpoint_format="hf")
        compare_hf(roundtrip_path, checkpoint / "first", "hf")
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
        reset_topology()

    def roundtrip(query_groups, targets, *, source_tp=2):
        checkpoint = root / f"gqa-{query_groups}-tp{source_tp}"
        topology(source_tp)
        source = make(source_tp, 0.001, query_groups)
        step(source)
        MegatronCheckpointer.save(checkpoint / "first", source, checkpoint_format="hf")
        initial_params = {
            name: param.detach().clone() for name, param in parameters(source).items()
        }
        initial_states = main_states(source)
        loss = step(source)
        MegatronCheckpointer.save(checkpoint / "next", source)
        reset_topology()

        for tp in targets:
            roundtrip_target(
                checkpoint,
                tp,
                source_tp,
                query_groups,
                initial_params,
                initial_states,
                loss,
            )

    def pipeline_step(state):
        schedule = import_module("megatron.core.pipeline_parallel.schedules")
        chunks = _phase4_chunks(state)
        opt = state["optimizer"]
        opt.zero_grad()
        for chunk in chunks:
            chunk.zero_grad_buffer()
        config = chunks[0].module.config
        config.grad_scale_func = opt.scale_loss
        config.finalize_model_grads_func = ddp.finalize_model_grads
        tokens = torch.arange(8, device=device).reshape(1, -1)
        mask = torch.ones(8, 8, dtype=torch.bool, device=device).triu(1)[None, None]

        microbatches = 2
        data = [iter([tokens] * microbatches) for _ in chunks]
        losses = schedule.get_forward_backward_func()(
            forward_step_func=lambda d, m: _real_forward_step(mask, d, m),
            data_iterator=data if len(chunks) > 1 else data[0],
            model=state["model"],
            num_microbatches=microbatches,
            seq_length=tokens.shape[-1],
            micro_batch_size=1,
        )
        assert opt.step()[0]
        loss = (
            torch.stack([item["loss"] for item in losses]).mean()
            if losses
            else torch.empty((), device=device)
        )
        broadcast(
            loss,
            src=parallel_state.get_pipeline_model_parallel_last_rank(),
            group=parallel_state.get_pipeline_model_parallel_group(),
        )
        return loss

    def pipeline_roundtrip():
        checkpoint = root / "pipeline"
        topology(2)
        source = make(2, 0.001, 2, layers=4)
        pipeline_step(source)
        MegatronCheckpointer.save(checkpoint / "first", source, checkpoint_format="hf")
        loss = pipeline_step(source)
        MegatronCheckpointer.save(checkpoint / "next", source)
        reset_topology()

        for vpp in (None, 2):
            topology(1, pp=2, vpp=vpp)
            target = make(1, 0.05, 2, pp=2, vpp=vpp, layers=4)
            load_preserving_buffers(checkpoint / "first", target)
            saved = checkpoint / f"pp2-vpp{vpp}"
            MegatronCheckpointer.save(saved, target, checkpoint_format="hf")
            compare_hf(saved, checkpoint / "first", "hf")
            torch.testing.assert_close(
                pipeline_step(target), loss, atol=0.035, rtol=0.015
            )
            MegatronCheckpointer.save(checkpoint / f"pp2-vpp{vpp}-stepped", target)
            expected = make(1, 0.05, 2, pp=2, vpp=vpp, layers=4)
            load_preserving_buffers(checkpoint / "next", expected)
            torch.testing.assert_close(
                parameters(target), parameters(expected), atol=0.002, rtol=0.08
            )
            torch.testing.assert_close(
                main_states(target), main_states(expected), atol=0.002, rtol=0.1
            )
            reset_topology()

            topology(2)
            restored = make(2, 0.05, 2, layers=4)
            load_preserving_buffers(saved, restored)
            returned = checkpoint / f"pp1-from-vpp{vpp}"
            MegatronCheckpointer.save(returned, restored, checkpoint_format="hf")
            compare_hf(returned, checkpoint / "first", "hf")
            reset_topology()

    def context_step(checkpoint, index, cp):
        topology(2, cp=cp)
        state = make(2, 0.001, 2, cp=cp)
        baseline = checkpoint / "cp1"
        if index == 0:
            step(state)
            MegatronCheckpointer.save(baseline, state, checkpoint_format="hf")
        else:
            load_preserving_buffers(checkpoint / ("cp2" if cp == 1 else "cp1"), state)
            returned = checkpoint / ("returned" if cp == 1 else "cp2")
            MegatronCheckpointer.save(returned, state, checkpoint_format="hf")
            compare_hf(returned, baseline, "hf")
        reset_topology()

    def context_roundtrip():
        checkpoint = root / "context"
        for index, cp in enumerate((1, 2, 1)):
            context_step(checkpoint, index, cp)

    if get_world_size() == 2:
        roundtrip_two_gpu(fp16=False)
        roundtrip_two_gpu(fp16=True)
    else:
        roundtrip(2, (2, 1))
        roundtrip(4, (4,))
        roundtrip(2, (2, 4), source_tp=4)
        pipeline_roundtrip()
        context_roundtrip()


def _fp32_master_from_remainder(fields, key):
    # TE rounds the high half into BF16. Undo the carry from the signed low half.
    name = key.removeprefix("optimizer.state.").removesuffix(".main_param_remainder")
    high = fields[name].view(torch.int16).to(torch.int32)
    low = fields[key].to(torch.int32)
    return (((high - (low < 0).to(torch.int32)) << 16) | (low & 0xFFFF)).view(
        torch.float32
    )


def _compare_trained_mixed(actual, baseline):
    model_keys = [k for k in baseline if not k.startswith("optimizer.")]
    opt_keys = [
        k
        for k in baseline
        if k.startswith("optimizer.") and baseline[k].dtype != torch.int16
    ]
    torch.testing.assert_close(
        {k: actual[k] for k in model_keys},
        {k: baseline[k] for k in model_keys},
        atol=0.002,
        rtol=0.08,
    )
    torch.testing.assert_close(
        {k: actual[k] for k in opt_keys},
        {k: baseline[k] for k in opt_keys},
        atol=0.01,
        rtol=0.15,
    )
    for key in baseline:
        if key.endswith(".main_param_remainder"):
            torch.testing.assert_close(
                _fp32_master_from_remainder(actual, key),
                _fp32_master_from_remainder(baseline, key),
                atol=0.002,
                rtol=0.08,
            )


def _compare_trained_metadata(first, second, read_objects):
    # Also verify persisted Adam step and grad scaler state in optimizer.json.
    m_first = read_objects(first / "optimizer.json")["optimizer"]
    m_second = read_objects(second / "optimizer.json")["optimizer"]
    s_first = m_first["_gdcp_megatron_optimizer"]
    s_second = m_second["_gdcp_megatron_optimizer"]
    assert s_first["grad_scalers"] and s_second["grad_scalers"]
    expected_scaler = s_first["grad_scalers"][0]
    assert all(
        scaler == expected_scaler
        for scaler in s_first["grad_scalers"] + s_second["grad_scalers"]
    )
    assert {k: v["step"] for k, v in s_second["parameters"].items()} == {
        k: v["step"] for k, v in s_first["parameters"].items()
    }
    if s_first["version"] == 2:
        clocks = lambda metadata: {
            name: group["step"]
            for group in metadata["param_groups"]
            for name in group["params"]
        }
        assert clocks(m_first) == clocks(m_second)


def _compare_hf_rank0(first, second, trained, optimizer_precision):
    from safetensors.torch import load_file

    from gdcp.desc import read_objects

    baseline = load_file(first / "model.safetensors")
    actual = load_file(second / "model.safetensors")
    assert actual.keys() == baseline.keys()
    if not trained:
        for name in actual:
            assert torch.equal(
                actual[name].reshape(-1).view(torch.uint8),
                baseline[name].reshape(-1).view(torch.uint8),
            ), name
        return
    if optimizer_precision in (torch.bfloat16, torch.float16):
        _compare_trained_mixed(actual, baseline)
    else:
        torch.testing.assert_close(actual, baseline, atol=2e-5, rtol=2e-3)
    _compare_trained_metadata(first, second, read_objects)


def _compare_hf_checkpoints(first, second, *, trained=False, optimizer_precision=None):
    error = None
    if get_rank() == 0:
        try:
            _compare_hf_rank0(first, second, trained, optimizer_precision)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
    box = [error]
    broadcast_object_list(box, src=0)
    if box[0] is not None:
        raise AssertionError(box[0])


def _phase7_check_real_group(inner, group, clock, precision_aware, active_only):
    if group["params"] or not active_only:
        assert group.get("step") == clock
    for main in group["params"]:
        slots = inner.state.get(main, {})
        if not slots:
            continue
        assert "step" not in slots
        if not precision_aware:
            continue
        dtype = torch.int16 if main.dtype == torch.bfloat16 else torch.float32
        assert slots["master_param"].dtype == dtype
        assert set(inner._scales[main]) == {"exp_avg", "exp_avg_sq"}
        assert all(
            slots[key].dtype == torch.bfloat16
            and torch.equal(
                inner._scales[main][key], torch.ones_like(inner._scales[main][key])
            )
            for key in ("exp_avg", "exp_avg_sq")
        )


def _phase7_check_real_clocks(state, clock, *, precision_aware, active_only=False):
    for child in _phase5_children(state):
        inner = child.optimizer
        for group in inner.param_groups:
            _phase7_check_real_group(inner, group, clock, precision_aware, active_only)


def _phase7_gpu_extra_modules(wrapped):
    model = wrapped.module.module
    yield model.decoder.layers[0].self_attention.linear_qkv, 1, None
    moe = model.decoder.layers[1].mlp
    fc = moe.experts.linear_fc1
    yield fc, fc.num_gemms, tuple(moe.local_expert_indices)


def _phase7_gpu_extra_expected(state, count, experts, *, replicated):
    if replicated and experts is not None:
        slots = state.scale.numel() // count
        rows = torch.arange(
            slots, dtype=state.scale.dtype, device=state.scale.device
        ).unsqueeze(1)
        cols = torch.tensor(
            [10 * (idx + 1) for idx in experts],
            dtype=state.scale.dtype,
            device=state.scale.device,
        ).unsqueeze(0)
        scale = (rows + cols).reshape(-1)
        amax = (rows + cols + 100).reshape(-1).expand_as(state.amax_history)
        return scale, amax
    delta = 0 if replicated else get_rank()
    sequence = torch.arange(
        state.scale.numel(), dtype=state.scale.dtype, device=state.scale.device
    )
    return sequence + 1 + delta, (sequence + 17 + delta).expand_as(state.amax_history)


def _phase7_gpu_extra_save(root, wrapped, *, replicated=False):
    DelayedScaling = import_module("transformer_engine.common.recipe").DelayedScaling
    fp8_autocast = import_module("transformer_engine.pytorch").fp8_autocast

    modules = list(_phase7_gpu_extra_modules(wrapped))
    for module, _, _ in modules:
        extra = module.get_extra_state()
        assert extra.dtype == torch.uint8 and extra.numel() == 0
    if not replicated:
        MegatronCheckpointer.save(
            root / "empty-extra", {"model": wrapped}, checkpoint_format="hf"
        )

    with fp8_autocast(
        enabled=True,
        fp8_recipe=DelayedScaling(amax_history_len=4, reduce_amax=False),
    ):
        for module, count, _ in modules:
            module.init_fp8_metadata(num_gemms=count)
    # Write deterministic scale/amax outside fp8_autocast so exit-time hooks
    # cannot clobber per-rank or replicated sentinels.
    for module, count, experts in modules:
        for direction in ("scaling_fwd", "scaling_bwd"):
            state = module.fp8_meta[direction]
            scale, amax = _phase7_gpu_extra_expected(
                state, count, experts, replicated=replicated
            )
            state.scale.copy_(scale)
            state.amax_history.copy_(amax)
    for module, count, _ in modules:
        raw = module.get_extra_state()
        assert raw.dtype == torch.uint8 and raw.numel() > 0
        if count > 1:
            assert len(module._split_extra_state(raw)) == count
    name = "replicated-extra" if replicated else "active-extra"
    MegatronCheckpointer.save(root / name, {"model": wrapped}, checkpoint_format="dcp")


def _phase7_verify_gpu_extra(wrapped, replicated):
    for module, count, experts in _phase7_gpu_extra_modules(wrapped):
        assert module.get_extra_state().numel() > 0
        assert module.fp8_meta["num_gemms"] == count
        for direction in ("scaling_fwd", "scaling_bwd"):
            state = module.fp8_meta[direction]
            scale, amax = _phase7_gpu_extra_expected(
                state, count, experts, replicated=replicated
            )
            torch.testing.assert_close(state.scale, scale, atol=0, rtol=0)
            torch.testing.assert_close(state.amax_history, amax, atol=0, rtol=0)


def _check_all_ranks(fn):
    error = None
    try:
        fn()
    except BaseException as exc:
        error = f"rank {get_rank()} {type(exc).__name__}: {exc}"
    gathered: list[str | None] = [None] * get_world_size()
    all_gather_object(gathered, error)
    failures = [msg for msg in gathered if msg is not None]
    if failures:
        raise AssertionError("; ".join(failures))


def _phase7_gpu_extra_load(root, wrapped, *, replicated=False):
    if not replicated:
        MegatronCheckpointer.load(root / "empty-extra", {"model": wrapped})
        _check_all_ranks(
            lambda: [
                (_ for _ in ()).throw(AssertionError("expected empty extra_state"))
                if module.get_extra_state().numel() != 0
                else None
                for module, _, _ in _phase7_gpu_extra_modules(wrapped)
            ]
        )
    name = "replicated-extra" if replicated else "active-extra"
    MegatronCheckpointer.load(root / name, {"model": wrapped})
    _check_all_ranks(lambda: _phase7_verify_gpu_extra(wrapped, replicated))
    if not replicated:
        with pytest.raises(ValueError, match="active target TransformerEngine"):
            MegatronCheckpointer.load(root / "empty-extra", {"model": wrapped})


def _real_vocab_check_child(child, parameters, oracle, check):
    optimizer = child.optimizer
    if not hasattr(child, "model_param_group_index_map"):
        for param, name in parameters.items():
            prefix = f"optimizer.state.{name}."
            check(prefix + "main_param", param, param)
            _real_vocab_check_slots(optimizer.state[param], prefix, param, 0, check)
        return
    for param, name in parameters.items():
        if param not in child.model_param_group_index_map:
            continue
        buffer, dtype, bucket = child.model_param_gbuf_map[param]
        entry = child.gbuf_ranges[buffer][dtype][bucket]["param_map"][param]
        group, index = child.model_param_group_index_map[param]
        main = optimizer.param_groups[group]["params"][index]
        prefix = f"optimizer.state.{name}."
        if (
            prefix + "main_param" in oracle
            and "master_param" not in optimizer.state[main]
        ):
            check(prefix + "main_param", param, main, entry["param"].start)
        _real_vocab_check_slots(
            optimizer.state[main], prefix, param, entry["param"].start, check
        )


def _real_vocab_check_slots(slots, prefix, param, offset, check):
    for slot, value in slots.items():
        if slot == "step":
            continue
        field = slot
        if slot == "master_param":
            field = (
                "main_param_remainder" if value.dtype == torch.int16 else "main_param"
            )
        check(prefix + field, param, value, offset)


@torch.no_grad()
def _real_vocab_oracle(state, checkpoint, tp_rank, *, write=False):
    from gdcp.adapters.megatron import _unwrap_model
    from safetensors.torch import load_file

    _, model = _unwrap_model(state["model"])
    oracle = load_file(checkpoint / "model.safetensors")
    parameters = {
        parameter: name
        for name, parameter in model.named_parameters()
        if name in _VOCAB_KEYS
    }

    def check(name, param, tensor, offset=0):
        full = oracle[name].view(-1)
        start = tp_rank * param.numel() + offset
        count = max(0, min(full.numel() - start, tensor.numel()))
        expected = torch.zeros_like(tensor, device="cpu")
        expected.view(-1)[:count].copy_(full[start : start + count])
        if write:
            tensor.copy_(expected)
        else:
            assert torch.equal(
                expected.view(-1).view(torch.uint8),
                tensor.detach().cpu().view(-1).view(torch.uint8),
            ), name

    for param, name in parameters.items():
        check(name, param, param)
    for child in _phase5_children(state):
        _real_vocab_check_child(child, parameters, oracle, check)


def _real_vocab_compare_metadata(first, second):
    from gdcp.desc import read_objects

    before = read_objects(first / "optimizer.json")
    after = read_objects(second / "optimizer.json")
    assert before["model"]["vocab"] == after["model"]["vocab"]
    a, b = before["optimizer"], after["optimizer"]
    assert a["_gdcp_megatron_optimizer"] == b["_gdcp_megatron_optimizer"]

    def groups(objects):
        return {
            name: {key: value for key, value in group.items() if key != "params"}
            for group in objects["param_groups"]
            for name in group["params"]
        }

    assert groups(a) == groups(b)


def _run_real_vocab_tp(
    root, checkpoint, previous, tp, rows, dtype, options, make, step, teardown, parallel
):
    target = make((1, tp, 1, tp), seed=913, lr=0.05, **options)
    reference = None
    try:
        MegatronCheckpointer.load(previous, target, unpadded_vocab_size=rows)
        reference = make((1, tp, 1, tp), seed=925, lr=0.02, initialize=False, **options)
        MegatronCheckpointer.load(checkpoint, reference, unpadded_vocab_size=rows)
        rank = parallel.get_tensor_model_parallel_rank()
        _check_all_ranks(
            lambda: (
                _real_vocab_oracle(target, checkpoint, rank),
                _real_vocab_oracle(reference, checkpoint, rank, write=True),
            )
        )
        next_prev = root / f"tp-{tp}"
        MegatronCheckpointer.save(
            next_prev, target, checkpoint_format="hf", unpadded_vocab_size=rows
        )
        _compare_hf_checkpoints(checkpoint, next_prev)
        _real_vocab_compare_metadata(checkpoint, next_prev)
        # Both runs use the same padded vocabulary and loss normalization.
        torch.testing.assert_close(step(target), step(reference), atol=0, rtol=0)
        paths = (root / f"target-next-{tp}", root / f"oracle-next-{tp}")
        for path, state in zip(paths, (target, reference), strict=True):
            MegatronCheckpointer.save(
                path, state, checkpoint_format="hf", unpadded_vocab_size=rows
            )
        _compare_hf_checkpoints(*paths, trained=True, optimizer_precision=dtype)
        return next_prev
    finally:
        target = None
        reference = None
        teardown()


def _run_real_vocab(root, case, make, step, teardown, parallel):
    rows = 53
    precision = case.startswith("te-")
    dtype = torch.bfloat16 if precision else torch.float32
    tied = case.endswith("-tied")
    distributed = case != "fp32-untied"
    options = {
        "bias": False,
        "moe": False,
        "dtype": dtype,
        "distributed": distributed,
        "vocab_rows": rows,
        "tied_vocab": tied,
    }
    checkpoint = root / "oracle"
    source = make((1, 2, 1, 2), seed=425, lr=0.001, **options)
    try:
        step(source)
        MegatronCheckpointer.save(
            checkpoint, source, checkpoint_format="hf", unpadded_vocab_size=rows
        )
    finally:
        del source
        teardown()

    previous = checkpoint
    for tp in (4, 1, 2):
        previous = _run_real_vocab_tp(
            root,
            checkpoint,
            previous,
            tp,
            rows,
            dtype,
            options,
            make,
            step,
            teardown,
            parallel,
        )


class _SequenceParallelLayerNorm(torch.nn.LayerNorm):
    def __init__(self, config, hidden_size, eps=1e-5, **_kwargs):
        super().__init__(hidden_size, eps=eps)
        self.returns_residual = False
        setattr(self.weight, "sequence_parallel", config.sequence_parallel)
        if self.bias is not None:
            setattr(self.bias, "sequence_parallel", config.sequence_parallel)


def _patch_sp_layernorms(spec):
    WrappedTorchNorm = import_module(
        "megatron.core.transformer.torch_norm"
    ).WrappedTorchNorm

    if spec.layer_norm is WrappedTorchNorm:
        spec.layer_norm = _SequenceParallelLayerNorm
    for layer_spec in spec.layer_specs:
        sub = layer_spec.submodules
        if sub.input_layernorm is WrappedTorchNorm:
            sub.input_layernorm = _SequenceParallelLayerNorm
        if sub.pre_mlp_layernorm is WrappedTorchNorm:
            sub.pre_mlp_layernorm = _SequenceParallelLayerNorm


def _check_real_moe_children(children, te, pp, stage):
    for index, child in enumerate(children):
        if te:
            RealFusedAdam = import_module(
                "transformer_engine.pytorch.optimizers"
            ).FusedAdam

            assert type(child.optimizer) is RealFusedAdam
        assert all(
            group["is_expert_parallel"] == bool(index)
            for group in child.optimizer.param_groups
        )
    if pp == 2 and stage == 0 and len(children) > 1:
        assert not children[1].gbuf_ranges


def _run_real_te_case(root, te_case, make, step, teardown):
    if te_case == "extra-state-gpu":
        layout = (1, 1, 2, 1)
        source = make(layout, bias=False, seed=425, lr=0.001, dtype=torch.bfloat16)
        _phase7_gpu_extra_save(root, source["model"])
        del source
        teardown()
        target = make(layout, bias=False, seed=913, lr=0.05, dtype=torch.bfloat16)
        _phase7_gpu_extra_load(root, target["model"])
        del target
        teardown()
        # Also exercise real TE grouped split/merge down to 1 local expert (EP=4).
        source = make(layout, bias=False, seed=425, lr=0.001, dtype=torch.bfloat16)
        _phase7_gpu_extra_save(root, source["model"], replicated=True)
        del source
        teardown()
        single = make((1, 1, 4, 1), bias=False, seed=913, lr=0.05, dtype=torch.bfloat16)
        _phase7_gpu_extra_load(root, single["model"], replicated=True)
        del single
        teardown()
        return

    moe = te_case != "dense-std"
    configurations = {
        "dense-std": ((1, 2, 1, 2), ((1, 1, 1, 1), (2, 2, 1, 2))),
        "grouped-moe": ((1, 2, 2, 2), ((1, 1, 4, 1), (1, 2, 1, 2), (2, 1, 1, 2))),
        "precision-aware": ((1, 2, 2, 2), ((1, 2, 2, 2), (1, 1, 4, 1))),
    }
    source_layout, targets = configurations[te_case]
    formats = FORMATS if te_case == "dense-std" else ("hf",)
    source = make(
        source_layout, bias=False, seed=425, lr=0.001, dtype=torch.bfloat16, moe=moe
    )
    step(source)
    if te_case == "precision-aware":
        assert all("_scales" in vars(c.optimizer) for c in _phase5_children(source))
    for fmt in formats:
        MegatronCheckpointer.save(root / f"first-{fmt}", source, checkpoint_format=fmt)
    expected_loss = step(source)
    MegatronCheckpointer.save(root / "next", source, checkpoint_format="hf")
    del source
    teardown()

    for index, layout in enumerate(targets):
        _run_real_te_target(
            root,
            te_case,
            moe,
            source_layout,
            formats,
            expected_loss,
            index,
            layout,
            make,
            step,
            teardown,
        )


def _run_real_te_target(
    root,
    te_case,
    moe,
    source_layout,
    formats,
    expected_loss,
    index,
    layout,
    make,
    step,
    teardown,
):
    target = make(layout, bias=False, seed=913, lr=0.05, dtype=torch.bfloat16, moe=moe)
    same_cold = te_case == "precision-aware" and layout == source_layout
    if te_case == "precision-aware" and not same_cold:
        step(target)
        step(target)
    for fmt in formats:
        MegatronCheckpointer.load(root / f"first-{fmt}", target)
        _phase7_check_real_clocks(
            target, 1, precision_aware=te_case == "precision-aware"
        )
        loaded = root / f"loaded-{index}-{fmt}"
        MegatronCheckpointer.save(loaded, target, checkpoint_format="hf")
        _compare_hf_checkpoints(root / "first-hf", loaded)
        loss = step(target)
        atol, rtol = (0, 0) if same_cold else (0.035, 0.015)
        torch.testing.assert_close(loss, expected_loss, atol=atol, rtol=rtol)
        _phase7_check_real_clocks(
            target, 2, precision_aware=te_case == "precision-aware", active_only=True
        )
        after = root / f"target-next-{index}-{fmt}"
        MegatronCheckpointer.save(after, target, checkpoint_format="hf")
        _compare_hf_checkpoints(
            root / "next",
            after,
            trained=not same_cold,
            optimizer_precision=torch.bfloat16,
        )
    del target
    teardown()


def _check_real_opt_child(child, family, index, cfg, dtype):
    if family == "multi-inst" and index == 0:
        assert child.ddp_config.num_distributed_optimizer_instances == 2
        is_expert = child.optimizer.param_groups[0]["is_expert_parallel"]
        assert get_world_size(child.data_parallel_group) == (1 if is_expert else 2)
    if not cfg["distributed"]:
        expected_name = (
            "FP32Optimizer"
            if dtype == torch.float32
            else "Float16OptimizerWithFloat16Params"
        )
        assert type(child).__name__ == expected_name
    if dtype == torch.float16:
        assert type(child.grad_scaler).__name__ == "DynamicGradScaler"


def _run_real_opt_case(root, optimizer_case, make, step, teardown):
    family, variant = optimizer_case
    if family == "multi-inst":
        moe = variant == "moe"
        dtype = torch.float32
        ep = 2 if moe else 1
        layouts = ((1, 1, ep, 1), (1, 2, ep, 1))
        configurations = (
            {"distributed": True, "instances": 2},
            {"distributed": True, "instances": 1},
        )
    else:
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32-moe": torch.float32,
        }[variant]
        moe = variant == "fp32-moe"
        ep = 2 if moe else 1
        layouts = ((1, 2, ep, 1), (1, 1, ep, 1))
        configurations = ({"distributed": False}, {"distributed": True})

    def build(index, seed, lr):
        state = make(
            layouts[index],
            bias=False,
            seed=seed,
            lr=lr,
            dtype=dtype,
            moe=moe,
            **configurations[index],
        )
        for child in state["optimizer"].chained_optimizers:
            _check_real_opt_child(child, family, index, configurations[index], dtype)
        return state

    for index, other in ((0, 1), (1, 0)):
        path = root / f"direction-{index}"
        source = build(index, 425, 0.001)
        step(source)
        MegatronCheckpointer.save(path / "first", source, checkpoint_format="hf")
        expected_loss = step(source)
        MegatronCheckpointer.save(path / "next", source, checkpoint_format="hf")
        del source
        teardown()

        target = build(other, 913, 0.05)
        MegatronCheckpointer.load(path / "first", target)
        MegatronCheckpointer.save(path / "loaded", target, checkpoint_format="hf")
        _compare_hf_checkpoints(path / "first", path / "loaded")
        if dtype == torch.float16:
            assert all(
                child.grad_scaler.scale.item() == 16
                for child in target["optimizer"].chained_optimizers
            )
        torch.testing.assert_close(
            step(target),
            expected_loss,
            atol=2e-5 if dtype == torch.float32 else 0.035,
            rtol=2e-3 if dtype == torch.float32 else 0.015,
        )
        MegatronCheckpointer.save(path / "target-next", target, checkpoint_format="hf")
        _compare_hf_checkpoints(
            path / "next", path / "target-next", trained=True, optimizer_precision=dtype
        )
        del target
        teardown()


def run_real_moe(
    root, case="all", *, optimizer_case=None, te_case=None, vocab_case=None
):
    from importlib.metadata import version

    assert version("megatron-core") == "0.20.1"
    vocab_te = vocab_case is not None and vocab_case.startswith("te-")
    if te_case is not None or vocab_te:
        assert version("transformer-engine") == "2.17.0"
    initial_pgs = set(c10d._world.pg_map)
    parallel = import_module("megatron.core.parallel_state")
    ddp = import_module("megatron.core.distributed")
    optim = import_module("megatron.core.optimizer")
    schedule = import_module("megatron.core.pipeline_parallel.schedules")
    GPTModel = import_module("megatron.core.models.gpt").GPTModel
    gpt_specs = import_module("megatron.core.models.gpt.gpt_layer_specs")
    AttnBackend = import_module("megatron.core.transformer.enums").AttnBackend
    TransformerConfig = import_module("megatron.core.transformer").TransformerConfig
    Float16Module = import_module("megatron.core.transformer.module").Float16Module
    seed_cuda = import_module(
        "megatron.core.tensor_parallel"
    ).model_parallel_cuda_manual_seed
    device = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False

    def make(
        layout,
        *,
        bias,
        seed,
        lr,
        distributed=True,
        instances=1,
        dtype=torch.float32,
        moe=True,
        vocab_rows=None,
        tied_vocab=False,
        initialize=True,
    ):
        pp, tp, ep, etp = layout
        te = te_case is not None or vocab_te
        precision_aware = te_case == "precision-aware" or vocab_te
        if initialize:
            parallel.initialize_model_parallel(
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
                num_distributed_optimizer_instances=instances,
                create_gloo_process_groups=False,
            )
        torch.manual_seed(seed)
        seed_cuda(seed)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            ffn_hidden_size=64,
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            pipeline_dtype=dtype,
            params_dtype=dtype,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            sequence_parallel=tp > 1,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=etp,
            num_moe_experts=4 if moe else None,
            moe_ffn_hidden_size=64,
            moe_layer_freq=[0, 1] if moe else [0, 0],
            moe_grouped_gemm=te and moe,
            moe_router_topk=4,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=moe,
            moe_token_dispatcher_type="allgather",
            moe_shared_expert_intermediate_size=None if te or bias or not moe else 32,
            moe_shared_expert_gate=moe and not bias and not te,
            moe_use_grouped_tensor=False,
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=bias,
            bias_activation_fusion=False,
            bias_dropout_fusion=False,
            attention_dropout=0,
            hidden_dropout=0,
            masked_softmax_fusion=False,
            **({"attention_backend": AttnBackend.unfused} if te else {}),
        )
        stage = parallel.get_pipeline_model_parallel_rank()
        spec = (
            gpt_specs.get_gpt_layer_with_transformer_engine_spec()
            if te and not moe
            else gpt_specs.get_gpt_decoder_block_spec(
                config, use_transformer_engine=te, pp_rank=stage
            )
        )
        if config.sequence_parallel and not te:
            _patch_sp_layernorms(spec)
        make_vocab_size_divisible_by = 32
        divisor = make_vocab_size_divisible_by * tp
        padded_vocab_size = (
            64 if vocab_rows is None else -(-vocab_rows // divisor) * divisor
        )
        module = GPTModel(
            config,
            spec,
            vocab_size=padded_vocab_size,
            max_sequence_length=8,
            share_embeddings_and_output_weights=tied_vocab,
            pre_process=stage == 0,
            post_process=stage == pp - 1,
        ).to(device)
        assert all(
            type(layer.mlp.experts).__name__
            == ("TEGroupedMLP" if te else "SequentialMLP")
            for layer in module.decoder.layers
            if moe and layer.layer_number == 2
        )
        if dtype != torch.float32:
            module = Float16Module(config, module)
        wrapped = ddp.DistributedDataParallel(
            config,
            ddp.DistributedDataParallelConfig(
                use_distributed_optimizer=distributed,
                num_distributed_optimizer_instances=instances,
                grad_reduce_in_fp32=not precision_aware,
            ),
            module,
        )
        with (
            nullcontext()
            if te
            else patch.object(optim, "USING_PYTORCH_OPTIMIZER", True)
        ):
            optimizer = optim.get_megatron_optimizer(
                optim.OptimizerConfig(
                    lr=lr,
                    clip_grad=0.0,
                    use_distributed_optimizer=distributed,
                    bf16=dtype == torch.bfloat16,
                    fp16=dtype == torch.float16,
                    params_dtype=dtype,
                    initial_loss_scale=16 if seed == 425 else 2,
                    loss_scale_window=2,
                    **(
                        {
                            "use_precision_aware_optimizer": True,
                            "main_params_dtype": torch.float32,
                            "main_grads_dtype": torch.bfloat16,
                            "exp_avg_dtype": torch.bfloat16,
                            "exp_avg_sq_dtype": torch.bfloat16,
                            "store_param_remainders": True,
                        }
                        if precision_aware
                        else {}
                    ),
                ),
                [wrapped],
                use_gloo_process_groups=False,
            )
        children = optimizer.chained_optimizers
        assert len(children) == (2 if moe and (ep != 1 or tp != etp) else 1)
        _check_real_moe_children(children, te, pp, stage)
        return {"model": wrapped, "optimizer": optimizer}

    def step(state):
        model, optimizer = state["model"], state["optimizer"]
        optimizer.zero_grad()
        model.zero_grad_buffer()
        config = model.module.config
        config.grad_scale_func = optimizer.scale_loss
        config.finalize_model_grads_func = ddp.finalize_model_grads
        tokens = torch.arange(8, device=device).reshape(1, -1)
        mask = torch.ones(8, 8, dtype=torch.bool, device=device).triu(1)[None, None]
        losses = schedule.get_forward_backward_func()(
            forward_step_func=lambda d, m: _real_forward_step(mask, d, m),
            data_iterator=iter([tokens, tokens]),
            model=model,
            num_microbatches=2,
            seq_length=8,
            micro_batch_size=1,
        )
        assert optimizer.step()[0]
        loss = (
            torch.stack([item["loss"] for item in losses]).mean()
            if losses
            else torch.empty((), device=device)
        )
        broadcast(
            loss,
            src=parallel.get_pipeline_model_parallel_last_rank(),
            group=parallel.get_pipeline_model_parallel_group(),
        )
        return loss

    def teardown():
        import gc

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        barrier()
        parallel.destroy_model_parallel()
        _real_destroy_extra_pgs(initial_pgs)

    if vocab_case is not None:
        _run_real_vocab(root, vocab_case, make, step, teardown, parallel)
        return
    if te_case is not None:
        _run_real_te_case(root, te_case, make, step, teardown)
        return
    if optimizer_case is not None:
        _run_real_opt_case(root, optimizer_case, make, step, teardown)
        return

    split = (1, 2, 2, 1)
    merged = (1, 2, 1, 2)
    wider = (1, 1, 4, 1)
    etp2 = (1, 2, 2, 2)
    mixed = (2, 1, 2, 1)
    bias_ep2 = (1, 1, 2, 1)
    # Upstream permits linear bias only at ETP=1 and requires bias-free shared
    # experts. Also, Megatron-Core 0.20.1 RowParallelLinear leaves
    # bias.sequence_parallel=True on ETP=1 experts when dense TP>1 (SP=True),
    # which cross-reduces expert biases across dense TP in finalize_model_grads,
    # and MLP.forward does inplace `output += bias` on EP=1 ETP=1 autograd views.
    # Exercise biased experts at TP=1 across EP=2 -> EP=4 and PP=2 (empty stage 0).
    cases = {
        "split": ((False, split, (merged, wider, etp2)),),
        "merge": ((False, merged, (split,)),),
        "bias": ((True, bias_ep2, (wider, mixed)),),
    }
    matrix = (
        cases[case]
        if case in cases
        else (
            (False, split, (merged, wider, etp2)),
            (False, merged, (split,)),
            (True, bias_ep2, (wider, mixed)),
        )
    )
    for bias, source_layout, targets in matrix:
        path = root / f"moe-{bias}-{source_layout[2]}"
        source = make(source_layout, bias=bias, seed=425, lr=0.001)
        step(source)
        MegatronCheckpointer.save(path / "first", source, checkpoint_format="hf")
        expected_loss = step(source)
        MegatronCheckpointer.save(path / "next", source, checkpoint_format="hf")
        del source
        teardown()

        for index, target_layout in enumerate(targets):
            target = make(target_layout, bias=bias, seed=913, lr=0.05)
            MegatronCheckpointer.load(path / "first", target)
            before, after = path / f"target-{index}", path / f"target-next-{index}"
            MegatronCheckpointer.save(before, target, checkpoint_format="hf")
            _compare_hf_checkpoints(path / "first", before)
            torch.testing.assert_close(
                step(target), expected_loss, atol=2e-5, rtol=2e-3
            )
            MegatronCheckpointer.save(after, target, checkpoint_format="hf")
            _compare_hf_checkpoints(path / "next", after, trained=True)
            del target
            teardown()


def run_replica_snapshots(root):
    from gdcp.adapters import megatron, torch_access

    snapshots = torch_access
    from gdcp.adapters.dcp import _SaveSession

    model = DDP(nn.Linear(4, 4, bias=False), parallel_groups(1))
    weight = model.module.weight.detach()
    weight.fill_(1)
    state = {"model": model}

    # Model a D2H boundary on CPU by forcing a private host copy for each
    # legacy digest and stage request, then for each fused snapshot request.
    def legacy_host(tensor, mode, pinned):
        assert mode == "read"
        return tensor.clone()

    baseline = root / "baseline"
    with (
        patch.object(megatron, "_snapshot_candidate", return_value=False),
        patch.object(
            torch_access.TorchAccessor,
            "_host_view",
            autospec=True,
            side_effect=lambda acc, key, size: memoryview(
                acc.tensors[key].detach().clone().numpy()
            ),
        ) as digest,
        patch.object(torch_access, "_stage_host", side_effect=legacy_host) as stage,
    ):
        MegatronCheckpointer.save(baseline, state, checkpoint_format="dcp")
    assert digest.call_count == 1
    writers = [-1] * get_world_size()
    all_gather_object(writers, stage.call_count)
    assert sorted(writers) == [0, 1]
    with patch.object(megatron, "_snapshot_candidate", return_value=True):
        _roundtrip_snapshots(root, state, weight, snapshots)
        if get_rank() == 1:
            weight.view(torch.uint8)[0, 0] ^= 1
        _check_snapshot_rejection(root, state, _SaveSession)
        if get_rank() == 1:
            weight.view(torch.uint8)[0, 0] ^= 1
        _check_snapshot_hash_failure(root, state, snapshots)


def _roundtrip_snapshots(root, state, weight, snapshots):
    original = snapshots._host_copy

    def snapshot_then_mutate(tensor):
        host = original(tensor)
        tensor.fill_(17)
        return host

    for fmt in FORMATS:
        path = root / fmt
        with patch.object(
            snapshots, "_host_copy", side_effect=snapshot_then_mutate
        ) as copy:
            MegatronCheckpointer.save(path, state, checkpoint_format=fmt)
        assert copy.call_count == 1
        assert torch.all(weight == 17)
        weight.zero_()
        MegatronCheckpointer.load(path, state)
        assert torch.all(weight == 1)


def _check_snapshot_rejection(root, state, session):
    for fmt in FORMATS:
        path = root / ("diverged-" + fmt)
        with (
            patch.object(
                session, "commit", side_effect=AssertionError("early commit")
            ) as commit,
            pytest.raises(
                ValueError, match="Megatron model replica differs for weight"
            ),
        ):
            MegatronCheckpointer.save(path, state, checkpoint_format=fmt)
        commit.assert_not_called()
        assert not path.exists()
        assert not list(root.glob("*diverged*"))


def _check_snapshot_hash_failure(root, state, snapshots):
    path = root / "hash-failed"
    fault = patch.object(
        snapshots, "_hash", side_effect=ValueError("injected SHA failure")
    )
    with fault if get_rank() == 0 else nullcontext():
        with pytest.raises(
            (RuntimeError, ValueError), match="replica digest|injected SHA failure"
        ):
            MegatronCheckpointer.save(path, state, checkpoint_format="dcp")
    assert not list(root.glob("*hash-failed*"))


def _dispatch_nccl_mode(root, mode):
    if mode.startswith("te-"):
        run_real_moe(root, te_case=mode.removeprefix("te-"))
    elif mode.startswith("real-vocab:"):
        run_real_moe(root, vocab_case=mode.removeprefix("real-vocab:"))
    elif mode.startswith("real-opt:"):
        _, family, variant = mode.split(":")
        run_real_moe(root, optimizer_case=(family, variant))
    elif mode.startswith("real-moe:"):
        _, _, moe_case = mode.partition(":")
        run_real_moe(root, moe_case or "all")
    else:
        run_real(root)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if sys.argv[2] == "real" or sys.argv[2].startswith(
        ("real-moe:", "real-opt:", "real-vocab:", "te-")
    ):
        torch.cuda.set_device(rank)
        backend = "nccl"
    else:
        backend = "gloo"
    timeout = (
        timedelta(seconds=30)
        if sys.argv[2] in ("meta", "streaming", "streaming-faults", "phase4")
        else None
    )
    init_process_group(
        backend,
        init_method=(root / f"store-{sys.argv[2]}").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    try:
        if backend == "nccl":
            _dispatch_nccl_mode(root, sys.argv[2])
        elif sys.argv[2].startswith("mixed-"):
            run_mixed_geometry(root, sys.argv[2])
        elif sys.argv[2] == "phase4":
            run_phase4(root, timeout)
        elif sys.argv[2] == "streaming-faults":
            run_streaming_faults(
                root,
                parallel_groups(1, timeout=timeout),
                parallel_groups(2, timeout=timeout),
            )
        elif sys.argv[2] in ("meta", "streaming"):
            groups = {tp: parallel_groups(tp, timeout=timeout) for tp in (1, 2, 4)}
            (run_meta if sys.argv[2] == "meta" else run_streaming)(root, groups)
        elif sys.argv[2] == "replica-snapshots":
            run_replica_snapshots(root)
        elif world_size == 2:
            run_two_rank_regressions(root, parallel_groups(1))
        else:
            groups = {tp: parallel_groups(tp) for tp in (1, 2, 4)}
            run_matrix(root, groups)
            run_rejections(root, groups)
            run_foreign_and_vocab(root, groups)
        if backend == "gloo":
            finish_gloo_work()
    finally:
        destroy_process_group()
