"""Canonical Megatron Adam state for sharded and replicated optimizers."""

import os
import sys
from abc import abstractmethod
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
from importlib import import_module
from itertools import chain, product
from math import isfinite, prod
from tempfile import TemporaryFile
from typing import Any, BinaryIO, NamedTuple

import numpy as np
import torch
from gdtensor_conn._torch_dist import dist
from torch import Tensor

from gdtensor.access import DTensorDataAccessor, _bind_strided_to
from gdtensor.builder import (
    Err,
    InvalidArgumentError,
    Ok,
    Replicate,
)

from gdtensor_conn.coord import GlooCoordinator, NcclCoordinator

from ..access import DataAccessorRequest
from ..state import CheckpointState, Component, RankContext
from . import _torch_runtime as runtime
from ._process_groups import unwrap_group
from .torch_access import (
    _flat_bytes,
    _byte_view,
    _packed_array,
    _copy_bytes,
    _tile_result,
)


_SCHEMA = "_gdcp_megatron_optimizer"
_MASTER = "main_param"
_MASTER_REMAINDER = "main_param_remainder"
_TE_CLASSES = {"TEFusedAdam", "TEFusedAdamW"}
_FIELD_DTYPES = {
    runtime._DTYPES[dtype]: dtype
    for dtype in (torch.float32, torch.bfloat16, torch.int16)
}
_WINDOW_BUDGET = 256 * 1024 * 1024
_SMALL_EXCHANGE_GATHER_BUDGET = 16 << 20
_GROUP_OPTIONS = {
    "lr",
    "betas",
    "eps",
    "weight_decay",
    "bias_correction",
    "amsgrad",
    "capturable",
    "fused",
    "foreach",
    "maximize",
    "differentiable",
    "decoupled_weight_decay",
    "default_config",
    "lr_mult",
    "wd_mult",
    "min_lr",
    "max_lr",
    "initial_lr",
    "start_wd",
    "end_wd",
    "optimizer",
    "is_expert_parallel",
    "is_decoupled_lr",
    "is_embedding",
    "use_decoupled_grad",
    "step",
    "name",
}
_TE_GROUP_OPTIONS = _GROUP_OPTIONS - {
    "amsgrad",
    "fused",
    "foreach",
    "capturable",
    "maximize",
    "differentiable",
    "decoupled_weight_decay",
}
_OPTIMIZER_ATTRS = (
    "gbuf_ranges",
    "model_param_gbuf_map",
    "model_param_group_index_map",
    "_get_main_param_and_optimizer_states",
    "_set_main_param_and_optimizer_states",
    "data_parallel_group",
    "optimizer",
)
_MOMENTS = {"exp_avg", "exp_avg_sq"}
_MIXED_PRECISION_GROUPS = (
    "float16_groups",
    "fp32_from_float16_groups",
    "fp32_from_fp32_groups",
)


def canonical_interval(shape, dp_size: int, dp_rank: int) -> tuple[int, int]:
    if not shape:
        return 0, 1
    rows, width = shape[0], prod(shape[1:])
    start, end = _chunk(rows, dp_size, dp_rank)
    return start * width, end * width


def _chunk(rows, size, rank):
    chunk = -(-rows // size)
    return min(rank * chunk, rows), min((rank + 1) * chunk, rows)


def _vocab_interval(rows, width, tp_size, tp_rank, dp_size=1, dp_rank=0):
    start, end = _chunk(rows, tp_size, tp_rank)
    left, right = _chunk(end - start, dp_size, dp_rank)
    return (start + left) * width, (start + right) * width


def _portable(value, label="optimizer state", *, allow_meta=False):
    if isinstance(value, Tensor) and value.device.type == "meta":
        if allow_meta and value.numel() == 1:
            return None
        raise ValueError(f"Megatron {label} must be concrete, got a meta tensor")
    if isinstance(value, Tensor) and value.numel() == 1:
        value = value.reshape(()).item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("non-finite float in Megatron optimizer state")
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(
            _portable(item, label, allow_meta=allow_meta) for item in value
        )
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {
            key: _portable(item, label, allow_meta=allow_meta)
            for key, item in value.items()
        }
    raise NotImplementedError(
        f"unsupported Megatron optimizer object {type(value).__name__}"
    )


@dataclass
class LocalShard:
    child: int
    group: int
    start: int
    end: int
    master: Tensor
    aliases_model: bool
    fields: dict[str, Tensor]
    step: int | float | None
    master_role: str | None = None


@dataclass(frozen=True)
class ShardRecord:
    child: int
    group: int
    start: int
    end: int
    fields: dict[str, torch.dtype]
    step: int | float | None
    aliases_model: bool
    master_role: str | None = None


@dataclass
class OptimizerReport:
    shards: dict[str, ShardRecord]
    groups: list[list[dict] | None]
    scalers: list[dict | None]
    classes: list[str | None]
    domains: dict[str, str]
    transport_ids: dict[str, tuple[str | None, str]]
    child_domains: list[str | None]
    distributed: bool | None = True
    instances: int | None = 1
    encodings: list[dict | None] | None = None
    group_clocks: list[list[tuple[bool, int | None]] | None] | None = None
    chained: bool = False


@dataclass(frozen=True)
class Transfer:
    key: str
    sender: int
    receiver: int
    input_offset: int
    output_offset: int
    count: int


def _vocab_transfers(key, physical, canonical, *, loading):
    """Intersect ordered (group rank, start, end) intervals in flat coordinates."""
    physical = (interval for interval in physical if interval[1] < interval[2])
    canonical = (interval for interval in canonical if interval[1] < interval[2])
    actual, logical = next(physical, None), next(canonical, None)
    while actual is not None and logical is not None:
        sender, p_start, p_end = actual
        receiver, c_start, c_end = logical
        start, end = max(p_start, c_start), min(p_end, c_end)
        if start < end:
            source, target = start - p_start, start - c_start
            yield (
                Transfer(key, receiver, sender, target, source, end - start)
                if loading
                else Transfer(key, sender, receiver, source, target, end - start)
            )
        if p_end <= c_end:
            actual = next(physical, None)
        if c_end <= p_end:
            logical = next(canonical, None)


def _physical_vocab_interval(rows, width, padded_rows, tp_rank, start, end):
    base = tp_rank * padded_rows * width
    return min(base + start, rows * width), min(base + end, rows * width)


def _batches(transfers, size: int):
    """Split a deterministic transfer stream by total elements in flight."""
    used = 0
    batch: list[Transfer] = []
    source = (item for item in transfers if item.count > 0)
    transfer = next(source, None)
    offset = 0
    while transfer is not None:
        count = min(size - used, transfer.count - offset)
        batch.append(_transfer_piece(transfer, offset, count))
        used += count
        offset += count
        if used == size:
            yield batch
            used, batch = 0, []
        if offset == transfer.count:
            transfer = next(source, None)
            offset = 0
    if batch:
        yield batch


def _transfer_piece(transfer, offset, count):
    return Transfer(
        transfer.key,
        transfer.sender,
        transfer.receiver,
        transfer.input_offset + offset,
        transfer.output_offset + offset,
        count,
    )


def _group_name(group):
    try:
        name = unwrap_group(dist.group.WORLD if group is None else group).group_name
        return name if isinstance(name, str) and name else None
    except (AttributeError, RuntimeError):
        return None


def _transport(group):
    group = dist.group.WORLD if group is None else group
    backends = dist.get_backend(group).split(",")
    if "gloo" in backends or "cpu:gloo" in backends:
        return group, torch.device("cpu")
    if "nccl" in backends or "cuda:nccl" in backends:
        bound = unwrap_group(group).bound_device_id
        return group, bound or torch.device("cuda", torch.cuda.current_device())
    raise NotImplementedError("Megatron optimizer exchange requires Gloo or NCCL")


def _import_te_optimizers(package: str):
    try:
        return import_module(package)
    except ModuleNotFoundError as exc:
        if exc.name in (
            "transformer_engine",
            "transformer_engine.pytorch",
            package,
        ):
            return None
        raise


def _is_te_fused_adam(inner):
    cls = type(inner)
    package = "transformer_engine.pytorch.optimizers"
    if cls.__name__ != "FusedAdam" or not (
        cls.__module__ == package or cls.__module__.startswith(package + ".")
    ):
        return False
    module = sys.modules.get(package) or _import_te_optimizers(package)
    return cls is getattr(module, "FusedAdam", None)


def _te_encoding(inner, config, kind):
    managed = getattr(inner, "master_weights", False)
    remainders = getattr(inner, "store_param_remainders", False)
    if type(managed) is not bool or type(remainders) is not bool:
        raise NotImplementedError("invalid TE FusedAdam master weight encoding")
    moments = tuple(
        getattr(inner, f"{field}_dtype", torch.float32)
        for field in ("exp_avg", "exp_avg_sq")
    )
    precision = getattr(config, "use_precision_aware_optimizer", False)
    native = getattr(config, "use_precision_aware_optimizer_no_fp8_or_ds_fp8", False)
    if (
        getattr(inner, "capturable", False)
        or any(
            group.get("capturable") or group.get("amsgrad")
            for group in inner.param_groups
        )
        or getattr(inner, "amsgrad", False)
    ):
        raise NotImplementedError(
            "TE FusedAdam capturable and AMSGrad modes are not supported"
        )
    if precision or native or managed:
        if (
            kind != "distributed"
            or precision is not True
            or native is not True
            or managed is not True
            or getattr(config, "main_params_dtype", torch.float32) != torch.float32
            or getattr(inner, "master_weight_dtype", None) != torch.float32
            or any(dtype not in (torch.float32, torch.bfloat16) for dtype in moments)
        ):
            raise NotImplementedError(
                "unsupported Megatron precision-aware optimizer encoding or wrapper"
            )
    elif remainders or moments != (torch.float32, torch.float32):
        raise NotImplementedError(
            "standard TE FusedAdam requires FP32 moments and no optimizer-managed master"
        )
    return {
        "master_weights": managed,
        "store_param_remainders": remainders,
        "exp_avg_dtype": runtime._DTYPES[moments[0]],
        "exp_avg_sq_dtype": runtime._DTYPES[moments[1]],
    }


def _inner_optimizer(child):
    if hasattr(child, "chained_optimizers"):
        raise NotImplementedError("nested Megatron ChainedOptimizer is not supported")
    if getattr(getattr(child, "ddp_config", None), "use_megatron_fsdp", False) or any(
        base.__name__ == "FullyShardedOptimizer" or "megatron_fsdp" in base.__module__
        for base in type(child).__mro__
    ):
        raise NotImplementedError("Megatron FullyShardedOptimizer is not supported")
    config = getattr(child, "config", None)
    if getattr(config, "optimizer_cpu_offload", False):
        raise NotImplementedError("Megatron optimizer CPU offload is not supported")
    if any("LayerWise" in base.__name__ for base in type(child).__mro__):
        raise NotImplementedError("Megatron layer-wise optimizer is not supported")
    if getattr(child, "is_stub_optimizer", False):
        return None, None
    missing = object()
    inner = getattr(child, "optimizer", missing)
    if inner is None:
        return None, None
    if inner is missing:
        raise NotImplementedError(
            "Megatron checkpointing requires DistributedOptimizer, "
            "Float16OptimizerWithFloat16Params or FP32Optimizer"
        )
    te = _is_te_fused_adam(inner)
    if not te and any(
        getattr(config, attr, False)
        for attr in (
            "use_precision_aware_optimizer",
            "use_precision_aware_optimizer_no_fp8_or_ds_fp8",
        )
    ):
        raise NotImplementedError(
            "Megatron precision-aware optimizer requires TE FusedAdam"
        )
    if not te and type(inner) not in (torch.optim.Adam, torch.optim.AdamW):
        raise NotImplementedError(
            "Megatron optimizers require PyTorch Adam or AdamW or TE FusedAdam "
            "(Apex FusedAdam and HybridDeviceOptimizer are not supported)"
        )
    if all(hasattr(child, attr) for attr in _OPTIMIZER_ATTRS[:-1]):
        return inner, "distributed"
    if not hasattr(child, "gbuf_ranges"):
        if all(hasattr(child, attr) for attr in _MIXED_PRECISION_GROUPS):
            return inner, "mixed"
        if not any(hasattr(child, attr) for attr in _MIXED_PRECISION_GROUPS) and (
            not hasattr(child, "grad_scaler")
        ):
            return inner, "fp32"
    raise NotImplementedError("unsupported Megatron optimizer wrapper")


def _child_domain(settings, params, *, default="dense"):
    declared = [
        options["is_expert_parallel"]
        for options in settings
        if "is_expert_parallel" in options
    ]
    if any(type(flag) is not bool for flag in declared):
        raise ValueError("Megatron optimizer is_expert_parallel must be a bool")
    domains = set(declared) | {
        not getattr(param, "allreduce", True) for param in params if param.requires_grad
    }
    if len(domains) > 1:
        raise ValueError(
            "Megatron optimizer is_expert_parallel disagrees with parameter allreduce"
        )
    if not domains:
        return default
    return "expert" if domains.pop() else "dense"


def _child_instances(child, topology):
    count = getattr(
        getattr(child, "ddp_config", None),
        "num_distributed_optimizer_instances",
        getattr(topology, "optimizer_instances", None) or 1,
    )
    if type(count) is not int or count < 1:
        raise ValueError("invalid Megatron distributed optimizer instance count")
    advisory = getattr(child, "distributed_optimizer_instance_id", 0)
    if type(advisory) is not int or not 0 <= advisory < count:
        raise ValueError("invalid Megatron distributed_optimizer_instance_id")
    return count


def _child_transport(child, topology, settings, instances):
    group = child.data_parallel_group
    if not dist.is_initialized():
        if group is not None:
            raise ValueError(
                "Megatron optimizer DP group requires initialized torch.distributed"
            )
        members = (topology.global_rank,)
    else:
        members = tuple(
            dist.get_process_group_ranks(
                group if group is not None else dist.group.WORLD
            )
        )
    if topology.global_rank not in members:
        raise ValueError("Megatron optimizer exchange group excludes the current rank")
    candidates = set()
    for domain, full in (
        ("dense", topology.dp_cp_members),
        ("expert", topology.edp_members),
    ):
        # The advisory ID comes from the expert grid even for dense children.
        # Use the position in the ordered full DP group for each domain.
        size = len(members)
        start = full.index(topology.global_rank) // size * size
        if len(full) == instances * size and members == full[start : start + size]:
            candidates.add(domain)
    domain = _child_domain(
        settings,
        child.model_param_gbuf_map,
        default="expert" if candidates == {"expert"} else "dense",
    )
    if domain not in candidates:
        raise ValueError(
            "Megatron optimizer data_parallel_group membership disagrees with "
            f"its {domain} domain (DP_CP or expert DP) or optimizer instances; "
            "expected a complete, ordered, contiguous intra-instance group"
        )
    return domain, _transport(group) if dist.is_initialized() else (
        None,
        torch.device("cpu"),
    )


def _group_settings(inner, *, te=False):
    group_settings = []
    allowed = _TE_GROUP_OPTIONS if te else _GROUP_OPTIONS
    included = _TE_GROUP_OPTIONS - {"step"} if te else _GROUP_OPTIONS
    for group in inner.param_groups:
        unknown = group.keys() - allowed - {"params", "param_names"}
        if unknown:
            raise NotImplementedError(
                f"unsupported Megatron optimizer group option {sorted(unknown)[0]}"
            )
        group_settings.append(
            {
                key: _portable(
                    value,
                    "optimizer group step" if key == "step" else "optimizer state",
                )
                for key, value in group.items()
                if key in included
            }
        )
    return group_settings


def _te_group_clock(step):
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("invalid TE FusedAdam optimizer group step")
    return step


def _adam_fields(name, main, state, group, loading):
    fields = {_MASTER: main}
    if loading or not state:
        return fields, None
    step = _portable(state.get("step"), f"{name} step")
    if step is not None and (type(step) not in (int, float) or step < 0):
        raise ValueError(f"{name}: invalid Megatron optimizer step")
    fields.update((key, value) for key, value in state.items() if key != "step")
    expected = {_MASTER}
    if step is not None:
        expected |= _MOMENTS
        if group.get("amsgrad"):
            expected.add("max_exp_avg_sq")
    if fields.keys() != expected:
        raise ValueError(f"{name}: incomplete or unsupported Megatron Adam state")
    return fields, step


def _te_fields(name, main, param, inner, state, loading):
    role = None
    fields = {_MASTER: main}
    slots = {field: field for field in sorted(_MOMENTS)}
    dtypes = {field: getattr(inner, f"{field}_dtype", torch.float32) for field in slots}
    if getattr(inner, "master_weights", False):
        if (
            main.dtype != param.dtype
            or main.device != param.device
            or main.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        ):
            raise ValueError(
                f"{name}: invalid TE FusedAdam sharded model parameter dtype or device"
            )
        remainder = (
            getattr(inner, "store_param_remainders", False)
            and main.dtype == torch.bfloat16
        )
        role = _MASTER_REMAINDER if remainder else _MASTER
        slots[role] = "master_param"
        dtypes[role] = torch.int16 if remainder else torch.float32
        fields = {}
    else:
        dtypes[_MASTER] = torch.float32
    if not loading and state:
        if state.keys() != set(slots.values()):
            raise ValueError(f"{name}: incomplete or unsupported TE FusedAdam state")
        fields.update((field, state[slot]) for field, slot in slots.items())
        if (
            role
            and isinstance(fields[role], Tensor)
            and (
                _shares_storage(fields[role], main)
                or _shares_storage(fields[role], param)
            )
        ):
            raise ValueError(f"{name}: TE FusedAdam master must use separate storage")
    return fields, role, dtypes


def _shares_storage(left, right):
    return (
        left.device == right.device
        and left.device.type != "meta"
        and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
    )


def _validate_field_tensors(name, fields, shape, external, *, dtypes=None, device=None):
    for key, tensor in fields.items():
        expected = torch.float32 if dtypes is None else dtypes[key]
        if (
            key == _MASTER
            and expected == torch.float32
            and isinstance(tensor, Tensor)
            and tensor.dtype != expected
        ):
            raise NotImplementedError(f"{name}: Megatron optimizer master must be FP32")
        if (
            not isinstance(tensor, Tensor)
            or tuple(tensor.shape) != shape
            or tensor.dtype != expected
            or not tensor.is_contiguous()
            or (device is not None and tensor.device != device)
            or (not external and tensor.device.type == "meta")
        ):
            raise ValueError(f"{name}.{key}: invalid Megatron optimizer shard tensor")


def _local_shard(
    name, index, child, inner, param, entry, group_settings, loading, external, te=False
):
    span = entry["param"]
    start, end = int(span.start), int(span.end)
    if not 0 <= start <= end <= param.numel():
        raise ValueError(f"{name}: invalid Megatron optimizer shard interval")
    if start == end:
        return None
    group_index, param_index = child.model_param_group_index_map[param]
    main = inner.param_groups[group_index]["params"][param_index]
    state = inner.state.get(main)
    role = None
    if te:
        fields, role, dtypes = _te_fields(name, main, param, inner, state, loading)
        step = None
        if tuple(main.shape) != (end - start,) or not main.is_contiguous():
            raise ValueError(f"{name}: invalid TE FusedAdam optimizer shard shape")
        _validate_field_tensors(
            name, fields, (end - start,), external, dtypes=dtypes, device=main.device
        )
    else:
        saved_main = main
        if not loading and state:
            raw = dict(child._get_main_param_and_optimizer_states(param))
            saved_main = raw.pop("param")
            raw.setdefault("step", state.get("step"))
            state = raw
        fields, step = _adam_fields(
            name, saved_main, state, group_settings[group_index], loading
        )
        _validate_field_tensors(name, fields, (end - start,), external)
    aliases = role is None and _shares_storage(main, param)
    if aliases and (
        param.dtype != main.dtype
        or not param.is_contiguous()
        or not main.is_contiguous()
        or main.storage_offset() != param.storage_offset() + start
    ):
        raise ValueError(f"{name}: FP32 master aliases the wrong model storage range")
    return LocalShard(index, group_index, start, end, main, aliases, fields, step, role)


def _record_parameter(param, names, seen, domain):
    name = names.get(id(param))
    if name is None:
        raise ValueError("Megatron optimizer parameter has no canonical model name")
    if name in seen:
        raise ValueError(f"{name}: Megatron chained optimizer parameter sets overlap")
    seen[name] = domain
    return name


def _collect_child_shards(
    index,
    child,
    inner,
    group_settings,
    names,
    seen,
    local,
    loading,
    external,
    domain,
    te=False,
):
    for param, (
        buffer,
        dtype,
        bucket,
    ) in child.model_param_gbuf_map.items():
        if not param.requires_grad:
            continue
        name = _record_parameter(param, names, seen, domain)
        entry = child.gbuf_ranges[buffer][dtype][bucket]["param_map"].get(param)
        if entry is None:
            continue
        shard = _local_shard(
            name,
            index,
            child,
            inner,
            param,
            entry,
            group_settings,
            loading,
            external,
            te,
        )
        if shard is not None:
            local[name] = shard


def _replicated_group_entries(index, group, models, masters, aliases, inner, kind):
    model_by_master = {
        id(master): model for model, master in zip(models, masters, strict=True)
    }
    model_by_master.update((id(param), param) for param in aliases)
    for master in group["params"]:
        param = model_by_master.pop(id(master), None) if kind == "mixed" else master
        if param is None and master.requires_grad:
            raise ValueError(
                "Megatron mixed-precision optimizer parameter is missing from wrapper maps"
            )
        if (param is None or not param.requires_grad) and inner.state.get(master):
            raise ValueError(
                "Megatron frozen or unmapped parameter has optimizer state"
            )
        if param is None or not param.requires_grad:
            continue
        if getattr(param, "main_param_sharded", False):
            raise ValueError("Megatron replicated optimizer has a sharded master")
        yield index, param, master
    if model_by_master:
        raise ValueError(
            "Megatron mixed-precision masters are missing from their group"
        )


def _replicated_parameters(child, inner, kind):
    if kind == "mixed":
        groups = zip(
            child.float16_groups,
            child.fp32_from_float16_groups,
            child.fp32_from_fp32_groups,
            strict=True,
        )
    else:
        groups = [((), (), ())] * len(inner.param_groups)
    for index, (group, (models, masters, aliases)) in enumerate(
        zip(inner.param_groups, groups, strict=True)
    ):
        yield from _replicated_group_entries(
            index, group, models, masters, aliases, inner, kind
        )


def _collect_replicated_shards(
    index,
    entries,
    inner,
    settings,
    names,
    seen,
    local,
    loading,
    external,
    domain,
    te=False,
):
    for group, param, master in entries:
        name = _record_parameter(param, names, seen, domain)
        if te:
            fields, _, dtypes = _te_fields(
                name, master, param, inner, inner.state.get(master), loading
            )
            step = None
            _validate_field_tensors(
                name,
                fields,
                tuple(param.shape),
                external,
                dtypes=dtypes,
                device=master.device,
            )
        else:
            fields, step = _adam_fields(
                name, master, inner.state.get(master), settings[group], loading
            )
            _validate_field_tensors(name, fields, tuple(param.shape), external)
        aliases = (
            master.device.type != "meta"
            and param.device.type != "meta"
            and master is param
        )
        local[name] = LocalShard(
            index, group, 0, master.numel(), master, aliases, fields, step
        )


def _shard_metadata(shard):
    return shard.child, shard.group, shard.fields, shard.step, shard.master_role


def _shard_schema(name, shards, numel):
    first = shards[0]
    end = 0
    for shard in shards:
        if shard.start != end or shard.end <= shard.start:
            raise ValueError(
                f"{name}: Megatron optimizer shards overlap or leave a gap"
            )
        if _shard_metadata(shard) != _shard_metadata(first):
            raise ValueError(f"{name}: Megatron optimizer fields or steps disagree")
        end = shard.end
    if end != numel:
        raise ValueError(
            f"{name}: Megatron optimizer shards do not cover the parameter"
        )
    return _shard_metadata(first)


def _replicated_row_metadata(name, shards, numel):
    metadata = _shard_metadata(shards[0])
    if any(
        (shard.start, shard.end) != (0, numel) or _shard_metadata(shard) != metadata
        for shard in shards
    ):
        raise ValueError(f"{name}: Megatron optimizer replica metadata differs")
    return metadata


def _row_schema(row, names, specs, distributed):
    schema = {}
    for name in specs:
        if name not in names:
            continue
        shards = sorted(
            (record[name] for record in row if name in record),
            key=lambda shard: shard.start,
        )
        if not shards or (not distributed and len(shards) != len(row)):
            raise ValueError(
                f"{name}: Megatron optimizer parameter has no owning DP rank"
            )
        numel = prod(specs[name].local_shape)
        schema[name] = (
            _shard_schema(name, shards, numel)
            if distributed
            else _replicated_row_metadata(name, shards, numel)
        )
    return schema


def _agree_shards(row, aliases, replica_intervals, replicated):
    for name, shard in chain.from_iterable(records.items() for records in row):
        if aliases.setdefault(name, shard.aliases_model) != shard.aliases_model:
            raise ValueError(f"{name}: Megatron FP32 master aliasing disagrees")
    if not replicated:
        return
    for rank, records in enumerate(row):
        intervals = {
            name: (shard.start, shard.end)
            for name, shard in records.items()
            if name in replicated
        }
        if replica_intervals.setdefault(rank, intervals) != intervals:
            raise ValueError(
                "Megatron optimizer replicated parameters have different DP shard intervals"
            )


def _owner_optimizer_reports(peer_rows, specs, domain, replicated, distributed):
    reference = None
    rows = []
    replica_intervals = {}
    aliases = {}
    for peers in peer_rows:
        ids = [peer.transport_ids.get(domain) for peer in peers]
        # Compare reports on the checkpoint group before any exchange. Probing
        # an unidentified transport with a collective could strand its peers.
        if len(peers) > 1 and any(i is not None and i[0] is None for i in ids):
            raise ValueError(
                f"cannot identify Megatron {domain} exchange process group"
            )
        if any(identity != ids[0] for identity in ids):
            raise ValueError(
                f"Megatron {domain} DP ranks disagree on the exchange process group"
            )
        names = {
            name
            for peer in peers
            for name, kind in peer.domains.items()
            if kind == domain
        }
        row = [
            {
                name: record
                for name, record in peer.shards.items()
                if peer.domains[name] == domain
            }
            for peer in peers
        ]
        if set().union(*row) != names or not names <= specs.keys():
            raise ValueError(
                f"Megatron optimizer parameter has no owning {domain} DP rank"
            )
        _agree_shards(row, aliases, replica_intervals, replicated)
        schema = _row_schema(row, names, specs, distributed)
        if reference is not None and schema != reference:
            raise ValueError(
                f"Megatron {domain} tensor parallel ranks disagree on optimizer parameters or fields"
            )
        reference = schema
        rows.append(row)
    assert reference is not None
    return reference, rows, {name for name, alias in aliases.items() if alias}


def _interval_signature(name, row):
    return tuple(
        (shard.start, shard.end) if (shard := records.get(name)) is not None else None
        for records in row
    )


def _check_endpoint_schema(name, first, other):
    if first == other:
        return
    if first is None or other is None:
        field = _MASTER
    elif first[:2] != other[:2]:
        field = "param_groups"
    elif first[3] != other[3]:
        field = "step"
    elif first[4] != other[4]:
        field = "master"
    else:
        field = sorted(
            key
            for key in first[2].keys() | other[2].keys()
            if first[2].get(key) != other[2].get(key)
        )[0]
    raise ValueError(f"Megatron optimizer replica differs for state.{name}.{field}")


def _agree_children(reports, loading):
    child_count = len(reports[0].classes)
    if any(len(report.classes) != child_count for report in reports):
        raise ValueError(
            "Megatron optimizer child inventories disagree; align param_group_process_group across ranks"
        )
    modes = {report.distributed for report in reports} - {None}
    instances = {report.instances for report in reports} - {None}
    if len(modes) > 1 or len(instances) > 1:
        raise ValueError(
            "Megatron optimizer modes or instance counts disagree across ranks"
        )
    distributed = next(iter(modes), True)
    count = next(iter(instances), 1)
    if not distributed and count != 1:
        raise ValueError(
            "Megatron replicated optimizers require one optimizer instance"
        )
    active = {}
    for child in range(child_count):
        peers = [report for report in reports if report.classes[child] is not None]
        if not peers:
            continue
        first = peers[0]
        if any(
            peer.classes[child] != first.classes[child]
            or peer.child_domains[child] != first.child_domains[child]
            or peer.groups[child] != first.groups[child]
            or (peer.encodings is None) != (first.encodings is None)
            or (
                peer.encodings is not None
                and peer.encodings[child] != first.encodings[child]
            )
            or (not loading and peer.scalers[child] != first.scalers[child])
            for peer in peers
        ):
            raise ValueError(
                "Megatron optimizer groups, classes, domains or grad scalers disagree; "
                "align param_group_process_group across ranks"
            )
        active[child] = first
    return distributed, count, active


def _agree_child_clocks(child, peer, reports, clocks, active_clocks):
    for group in range(len(peer.groups[child])):
        active = {
            step
            for report in reports
            if report.classes[child] is not None
            for has_params, step in (report.group_clocks[child][group],)
            if has_params
        }
        if len(active) > 1:
            raise ValueError(
                f"TE FusedAdam child {child} group {group} has conflicting active clocks"
            )
        if active:
            clock = next(iter(active))
            clocks[child, group] = active_clocks[child, group] = clock
        else:
            clocks[child, group] = None
    if (
        peer.distributed
        and len({step for (c, _), step in active_clocks.items() if c == child}) > 1
    ):
        raise ValueError(f"TE FusedAdam child {child} has inconsistent group clocks")


def _agree_group_clocks(reports, active_children):
    clocks = {}
    active_clocks = {}
    synchronized = any(report.chained for report in reports)
    for child, peer in active_children.items():
        if peer.classes[child] in _TE_CLASSES:
            _agree_child_clocks(child, peer, reports, clocks, active_clocks)
    if synchronized and len(set(active_clocks.values())) > 1:
        raise ValueError(
            "TE FusedAdam chained optimizers have inconsistent group clocks"
        )
    return clocks


def _instance_rows(grid, owner, tp_size, dp_size, instances, reports):
    intra_size = dp_size // instances
    return (
        [reports[grid[(*owner, t, k * intra_size + d)]] for d in range(intra_size)]
        for t, k in product(range(tp_size), range(instances))
    )


def _count_replica_fields(expected, name, tp, rows, canonical, distributed):
    for row in rows:
        record = next(records[name] for records in row if name in records)
        expected.update(
            (name, field, tp, dp if distributed else 0)
            for dp, records in enumerate(row)
            if canonical or name in records
            for field in record.fields
        )


def _group_rows_by_tp(layouts_for_name, is_replicated):
    by_tp = defaultdict(list)
    for instances, rows in layouts_for_name:
        for row_index, row in enumerate(rows):
            by_tp[0 if is_replicated else row_index // instances].append(row)
    return by_tp


def _replica_expectations(layouts, specs, replicated, distributed):
    expected = Counter()
    canonical_check = set()
    for name in replicated:
        by_tp = _group_rows_by_tp(layouts[name], type(specs[name].tp) is Replicate)
        canonical = getattr(specs[name], "vocab_padded_rows", None) is not None or (
            distributed
            and any(
                len({_interval_signature(name, row) for row in rows}) > 1
                for rows in by_tp.values()
            )
        )
        if canonical:
            canonical_check.add(name)
        for tp, rows in by_tp.items():
            _count_replica_fields(expected, name, tp, rows, canonical, distributed)
    return canonical_check, expected


def _assign_domain_specs(
    name, domain, spec, param_owners, topology, dense_specs, expert_specs
):
    for owner in param_owners:
        if domain == "expert" and not isinstance(owner, tuple):
            raise ValueError(
                f"{name}: dense model parameter uses expert optimizer transport"
            )
        if domain == "expert":
            expert_specs[owner][name] = spec
            continue
        stage = owner[0] if isinstance(owner, tuple) else owner
        if isinstance(owner, tuple) and (
            topology.ep_size != 1 or topology.etp_size != topology.tp_size
        ):
            raise ValueError(
                f"{name}: routed expert requires expert optimizer transport"
            )
        dense_specs[stage][name] = spec


def _agree_reports(
    all_reports, cells, expert_cells, loading, specs, owners, topology, external
):
    distributed, instances, active_children = _agree_children(all_reports, loading)
    tied = {name for name, stages in owners.items() if len(stages) > 1}
    routed = {
        name for name, owned in owners.items() if owned and isinstance(owned[0], tuple)
    }
    replicated = (
        {name for name, spec in specs.items() if type(spec.tp) is Replicate}
        - tied
        - routed
        if not loading
        and not external
        and distributed
        and instances == 1
        and topology.tp_size > 1
        else set()
    )
    domains = defaultdict(set)
    for report in all_reports:
        for name, domain in report.domains.items():
            domains[name].add(domain)
    if any(len(kinds) != 1 for kinds in domains.values()):
        raise ValueError("Megatron optimizer parameter transport domains disagree")
    domains = {name: next(iter(kinds)) for name, kinds in domains.items()}

    dense_specs, expert_specs = defaultdict(dict), defaultdict(dict)
    for name, domain in domains.items():
        _assign_domain_specs(
            name, domain, specs[name], owners[name], topology, dense_specs, expert_specs
        )

    child_domains = {
        peer.child_domains[child] for child, peer in active_children.items()
    }
    dense_instances = instances if "dense" in child_domains else 1
    expert_instances = instances if "expert" in child_domains else 1
    if topology.dp_cp_size % dense_instances or topology.edp_size % expert_instances:
        raise ValueError(
            "Megatron optimizer instances must divide their DP domain size"
        )
    stages = [
        _owner_optimizer_reports(
            _instance_rows(
                cells,
                (stage,),
                topology.tp_size,
                topology.dp_cp_size,
                dense_instances,
                all_reports,
            ),
            dense_specs[stage],
            "dense",
            replicated,
            distributed,
        )
        for stage in range(topology.pp_size)
    ]
    experts = {
        (stage, ep): _owner_optimizer_reports(
            _instance_rows(
                expert_cells,
                (stage, ep),
                topology.etp_size,
                topology.edp_size,
                expert_instances,
                all_reports,
            ),
            expert_specs[stage, ep],
            "expert",
            set(),
            distributed,
        )
        for stage in range(topology.pp_size)
        for ep in range(topology.ep_size)
    }

    for name in tied:
        first, *remaining = owners[name]
        for stage in remaining:
            _check_endpoint_schema(
                name, stages[first][0].get(name), stages[stage][0].get(name)
            )
    layouts = defaultdict(list)
    for schema, rows, _ in stages:
        for name in schema:
            layouts[name].append((dense_instances, rows))
    for schema, rows, _ in experts.values():
        for name in schema:
            layouts[name].append((expert_instances, rows))
    checked = (
        {
            name
            for name, domain in domains.items()
            if not distributed
            or instances > 1
            or name in tied
            or (
                type(specs[name].tp) is Replicate
                and (topology.etp_size if domain == "expert" else topology.tp_size) > 1
            )
        }
        if not loading and not external
        else set()
    )
    canonical_check, expected_digests = _replica_expectations(
        layouts, specs, checked, distributed
    )
    reference = {
        name: record
        for schema, _, _ in chain(stages, experts.values())
        for name, record in schema.items()
    }
    memberships = defaultdict(list)
    field_schema = {}
    child_steps = {}
    for name, (child, group, fields, step, role) in reference.items():
        if step is not None and child_steps.setdefault(child, step) != step:
            raise ValueError(
                f"{name}: Megatron optimizer child has inconsistent Adam steps"
            )
        memberships[child, group].append(name)
        field_schema[name] = {
            "fields": {
                key: runtime._DTYPES[dtype] for key, dtype in sorted(fields.items())
            },
            "step": step,
        }
        if role is not None:
            field_schema[name]["master"] = _master_schema_entry(role)
    clocks = {} if loading else _agree_group_clocks(all_reports, active_children)
    classes = [peer.classes[child] for child, peer in active_children.items()]
    version = 2 if _TE_CLASSES.intersection(classes) else 1
    param_groups = [
        {
            **options,
            "params": memberships[child, group],
            **(
                {"step": clocks.get((child, group))}
                if peer.classes[child] in _TE_CLASSES
                else {}
            ),
        }
        for child, peer in active_children.items()
        for group, options in enumerate(peer.groups[child])
    ]
    dense_size = topology.dp_cp_size // dense_instances
    expert_size = topology.edp_size // expert_instances
    dense_index = topology.tp_rank * dense_instances
    expert_index = topology.etp_rank * expert_instances
    if dense_instances > 1:
        dense_index += topology.dp_cp_rank // dense_size
    if expert_instances > 1:
        expert_index += topology.edp_rank // expert_size
    schema = {
        "version": version,
        "classes": classes,
        "group_counts": [
            len(peer.groups[child]) for child, peer in active_children.items()
        ],
        "grad_scalers": [
            peer.scalers[child] for child, peer in active_children.items()
        ],
        "parameters": field_schema,
    }
    if version == 2:
        schema["encodings"] = [
            peer.encodings[child] for child, peer in active_children.items()
        ]
    return (
        stages[topology.pp_rank][1][dense_index],
        experts[topology.pp_rank, topology.ep_rank][1][expert_index],
        {name: domain for name, domain in sorted(domains.items())},
        {(stage,): aliases for stage, (_, _, aliases) in enumerate(stages)}
        | {((stage, ep),): aliases for (stage, ep), (_, _, aliases) in experts.items()},
        canonical_check,
        param_groups,
        schema,
        distributed,
        instances,
        active_children,
        expected_digests,
    )


def _parameter_transfers(key, name, shape, size, records, loading):
    _, chunk = canonical_interval(shape, size, 0)
    for meg_rank, record in enumerate(records):
        shard = record.get(name)
        if shard is None:
            continue
        yield from _shard_transfers(key, shape, size, chunk, meg_rank, shard, loading)


def _shard_transfers(key, shape, size, chunk, meg_rank, shard, loading):
    # Scalar owners broadcast on save. One canonical copy suffices on load.
    coordinates = (
        range(shard.start // chunk, (shard.end - 1) // chunk + 1)
        if shape
        else range(1 if loading else size)
    )
    for canon_rank in coordinates:
        canon_start, canon_end = canonical_interval(shape, size, canon_rank)
        start = max(canon_start, shard.start)
        end = min(canon_end, shard.end)
        actual = meg_rank, start - shard.start
        canonical = canon_rank, start - canon_start
        (sender, source), (receiver, target) = (
            (canonical, actual) if loading else (actual, canonical)
        )
        yield Transfer(key, sender, receiver, source, target, end - start)


def _round_peers(batch, rank, size):
    sends: list[list[Transfer]] = [[] for _ in range(size)]
    receives: list[list[Transfer]] = [[] for _ in range(size)]
    for item in batch:
        if item.sender == rank:
            sends[item.receiver].append(item)
        if item.receiver == rank:
            receives[item.sender].append(item)
    send_sizes = [sum(item.count for item in peer) for peer in sends]
    receive_sizes = [sum(item.count for item in peer) for peer in receives]
    return sends, receives, send_sizes, receive_sizes


class _PackedExchange(NamedTuple):
    payload: Tensor
    output: Tensor
    receive: Tensor
    send_sizes: list[int]
    receive_sizes: list[int]
    receives: list[list[Transfer]]
    gathered: list[Tensor] | None
    starts: list[int]


def _prepare_gather(transport, batch, payload, width):
    # Every rank sees the same full batch. Each sender packs by receiver
    # rank, so the prefix before our rank locates our slice in its row.
    totals = [0] * transport.size
    starts = [0] * transport.size
    for item in batch:
        totals[item.sender] += item.count
        if item.receiver < transport.rank:
            starts[item.sender] += item.count
    row_bytes = max(totals) * width
    if not row_bytes or row_bytes * transport.size > _SMALL_EXCHANGE_GATHER_BUDGET:
        return payload, None, []
    # Allocate and pad inside the packing guard, before the readiness vote.
    padded = payload.new_zeros(row_bytes // payload.element_size())
    padded[: payload.numel()].copy_(payload)
    rows = [torch.empty_like(padded) for _ in totals]
    return padded, rows, starts


def _pack_exchange(transport, batch, source, send, receive):
    sends, receives, send_sizes, receive_sizes = _round_peers(
        batch, transport.rank, transport.size
    )
    offset = 0
    for item in chain.from_iterable(sends):
        send.narrow(0, offset, item.count).copy_(source(item))
        offset += item.count
    payload = send.narrow(0, 0, offset)
    output = receive.narrow(0, 0, sum(receive_sizes))
    if send.dtype != torch.float32:
        # NCCL has no int16 datatype. Transport native field bits as bytes.
        width = send.element_size()
        payload = payload.view(torch.uint8)
        send_sizes = [size * width for size in send_sizes]
        receive_sizes = [size * width for size in receive_sizes]
    payload, rows, starts = _prepare_gather(
        transport, batch, payload, send.element_size()
    )
    return _PackedExchange(
        payload,
        output,
        output.view(payload.dtype),
        send_sizes,
        receive_sizes,
        receives,
        rows,
        starts,
    )


def _exchange_packed(transport, packed):
    if packed.gathered is not None:
        dist.all_gather(packed.gathered, packed.payload, group=transport.group)
        return
    dist.all_to_all_single(
        packed.receive,
        packed.payload,
        packed.receive_sizes,
        packed.send_sizes,
        group=transport.group,
    )


def _unpack_exchange(packed, consume):
    offset = 0
    for sender, items in enumerate(packed.receives):
        output = packed.output
        if packed.gathered is not None:
            output = packed.gathered[sender].view(output.dtype)
            offset = packed.starts[sender]
        for item in items:
            consume(item, output.narrow(0, offset, item.count))
            offset += item.count


@dataclass(frozen=True)
class OptimizerField:
    name: str
    field: str
    local_size: int
    max_size: int
    transfer_size: int
    domain: str = "dense"
    owner_key: tuple[tuple[int, int], ...] = ()
    dtype: torch.dtype = torch.float32
    transport: str = "dp"


@dataclass(frozen=True)
class Window:
    keys: tuple[str, ...]
    verifies: bool
    local_size: int
    rounds: int
    domain: str
    dtype: torch.dtype
    transport: str = "dp"


def _window_plan(tensor_ids, fields, verifies, window_limit, round_limit):
    windows: list[Window] = []
    locations: dict[str, tuple[int, int]] = {}
    keys: list[str] = []
    current = ((), "dense", (), torch.float32, "dp")
    maximum = local = transferred = 0
    mutable_seen = legacy_order = False

    def close_window():
        dtype = current[3]
        rounds = -(-transferred // max(1, round_limit // dtype.itemsize))
        windows.append(
            Window(
                tuple(keys),
                bool(current[0]),
                local,
                rounds,
                current[1],
                dtype,
                current[4],
            )
        )

    for key in tensor_ids:
        field = fields[key]
        verify = verifies(field)
        boundary = (verify, field.domain, field.owner_key, field.dtype, field.transport)
        nbytes = field.max_size * field.dtype.itemsize
        legacy_order |= bool(verify) and mutable_seen
        mutable_seen |= not verify
        if keys and (current != boundary or maximum + nbytes > window_limit):
            close_window()
            keys, maximum, local, transferred = [], 0, 0, 0
        locations[key] = (len(windows), local)
        keys.append(key)
        current = boundary
        maximum += nbytes
        local += field.local_size
        transferred += field.transfer_size
    if keys:
        close_window()
    return windows, locations, legacy_order


def _master_schema_entry(role):
    master = {"field": role, "dtype": "F32"}
    if role == _MASTER_REMAINDER:
        master.update(dtype="I16", model_dtype="BF16")
    return master


def _build_coordinator(group, device, size):
    if size <= 1:
        return None
    if device.type == "cpu":
        return GlooCoordinator(group)
    index = device.index
    return NcclCoordinator(
        torch.cuda.current_device() if index is None else index, group
    )


@dataclass(frozen=True)
class Transport:
    group: Any
    device: torch.device
    rank: int
    size: int
    coordinator: GlooCoordinator | NcclCoordinator | None

    @classmethod
    def build(cls, group, device, rank, size):
        return cls(group, device, rank, size, _build_coordinator(group, device, size))


def _vocab_transport(ctx):
    coordinator = ctx.coordinator
    if isinstance(coordinator, NcclCoordinator):
        device = torch.device("cuda", coordinator.device_index)
    else:
        device = torch.device("cpu")
    return Transport(
        getattr(coordinator, "group", None),
        device,
        ctx.rank,
        ctx.world_size,
        coordinator,
    )


@dataclass(frozen=True)
class TransferEvent:
    window: Window
    transport: Transport


@dataclass(frozen=True)
class WorldVerifyEvent:
    pass


class _StreamState(Enum):
    UNARMED = auto()
    ARMED = auto()
    SETTLED = auto()


def _write_all_bytes(stream: BinaryIO, data: memoryview, label: str) -> None:
    offset = 0
    while offset < data.nbytes:
        written = stream.write(data[offset:])
        if not written:
            raise OSError(f"incomplete write {label}")
        offset += written


def _read_all_bytes(stream: Any, data: memoryview, label: str) -> None:
    offset = 0
    while offset < data.nbytes:
        count = stream.readinto(data[offset:])
        if not count:
            raise OSError(f"incomplete read {label}")
        offset += count


def _project_window_locations(window, fields, verifies_fn, window_index, locations):
    owns = window.keys[0] in fields
    if not owns and window.transport != "vocab":
        return None
    local_size = 0
    verifies = owns and verifies_fn(fields[window.keys[0]])
    for key in window.keys if owns else ():
        field = fields[key]
        assert verifies == verifies_fn(field)
        locations[key] = (window_index, local_size)
        local_size += field.local_size
    return Window(
        window.keys,
        verifies,
        local_size,
        window.rounds,
        window.domain,
        window.dtype,
        window.transport,
    )


def _project_all_windows(global_windows, fields, verifies_fn, windows, locations):
    for window in global_windows:
        projected = _project_window_locations(
            window, fields, verifies_fn, len(windows), locations
        )
        if projected is not None:
            windows.append(projected)


def _record_window_digests(window, fields, locations, canonical, report):
    for key in window.keys:
        if key not in fields:
            continue
        field = fields[key]
        _, start = locations[key]
        report[field.name, field.field] = _shard_digest(
            canonical.narrow(0, start, field.local_size)
        )


def _abort_stream_schedule(
    schedule, event_pos, next_event, world_size, world_coordinator
):
    while event_pos() < len(schedule):
        event = schedule[event_pos()]
        next_event()
        if isinstance(event, WorldVerifyEvent) and world_size > 1:
            assert world_coordinator is not None
            world_coordinator.vote(False)
        if isinstance(event, WorldVerifyEvent):
            break
        if event.window.rounds and event.transport.coordinator is not None:
            # The next vote makes all peers skip the rest of this event.
            event.transport.coordinator.vote(False)


def _append_alias_digests(field, start, model_offset, round_limit, canonical, target):
    limit = max(1, round_limit // field.dtype.itemsize)
    for offset in range(0, field.local_size, limit):
        count = min(limit, field.local_size - offset)
        digest = _shard_digest(canonical.narrow(0, start + offset, count))
        target.append((field.name, model_offset + offset, count, digest))


def _split_transfers(transfers, rank):
    """Every participant sees the same remote stream, even ranks with no traffic."""
    local, remote = [], []
    self_sizes = Counter()
    for item in transfers:
        if item.sender != item.receiver:
            remote.append(item)
            continue
        self_sizes[item.sender] += item.count
        if item.sender == rank:
            local.append(item)
    return local, remote, max(self_sizes.values(), default=0)


def _peer_batches(window, transfers, rank, limit, local, remote, largest_local):
    # Preserve the packing and abort boundaries leading up to the global
    # alias verdict. Mutable payloads can batch local and remote work independently.
    if window.verifies:
        for i, batch in enumerate(_batches(transfers, limit), 1):
            direct, peers, _ = _split_transfers(batch, rank)
            yield direct, peers, i == window.rounds
        return
    # Even an idle participant must reach the same readiness votes.
    total = max(largest_local, sum(t.count for t in remote))
    direct = _batches(local, limit)
    peers = _batches(remote, limit)
    for offset in range(0, total, limit):
        yield next(direct, []), next(peers, []), offset + limit >= total


class _OptimizerAccessor(DTensorDataAccessor):
    request: DataAccessorRequest
    loading: bool
    _state: _StreamState

    @abstractmethod
    def _access(self, global_range, callback, /, *, loading): ...

    @abstractmethod
    def _field_tile(self, key, local, width, counts, packed): ...

    def read_to_buffer(self, global_range, read_to_buffer):
        return self._access(global_range, read_to_buffer, loading=False)

    def write_from_buffer(self, global_range, write_from_buffer):
        return self._access(global_range, write_from_buffer, loading=True)

    @_bind_strided_to(read_to_buffer)
    def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
        return self._tile(key, base, width, counts, strides, buffer, False)

    @_bind_strided_to(write_from_buffer)
    def _write_strided_from_buffer(self, key, base, width, counts, strides, buffer):
        return self._tile(key, base, width, counts, strides, buffer, True)

    @_tile_result
    def _tile(self, key, base, width, counts, strides, buffer, loading):
        if self._state is not _StreamState.ARMED or self.loading != loading:
            raise RuntimeError("invalid Megatron optimizer access mode")
        if self.request.local_tile is None:
            return NotImplemented
        local = self.request.local_tile(key, base, width, counts, strides)
        if local is None:
            return NotImplemented
        packed = _packed_array(buffer, width, counts, loading)
        return self._field_tile(key, local, width, counts, packed)


class StreamingMegatronOptimizerAccessor(_OptimizerAccessor):
    """Exchange one canonical DP window at a time around ordered storage I/O.

    The adapter holds O(window budget + largest canonical shard) payload bytes.
    GDTensor's rank executor also copies one plan range at a time into Python
    bytes, adding O(largest piece). Legacy interleaved FP32 loads spool mutable
    canonical windows to a local temporary file until verification succeeds.
    """

    def __init__(
        self,
        optimizer: "OptimizerState",
        fields: dict[str, OptimizerField],
        request: DataAccessorRequest,
        *,
        global_fields: dict[str, OptimizerField] | None = None,
    ):
        self.optimizer = optimizer
        self.fields = fields
        self.global_fields = fields if global_fields is None else global_fields
        self.request = request
        self.loading = request.mode == "load"
        self.transports = {}
        for domain, (group, device) in optimizer.transports.items():
            _, rank, size = optimizer._coordinates(domain)
            self.transports[domain] = Transport.build(group, device, rank, size)
        if any(field.transport == "vocab" for field in self.global_fields.values()):
            self.transports["vocab"] = _vocab_transport(optimizer.ctx)
        defer_all = self.loading and (
            getattr(optimizer, "vocab_mode", False)
            and getattr(optimizer, "has_aliased", False)
        )
        if (getattr(optimizer, "vocab_names", ()) or defer_all) and not getattr(
            optimizer, "distributed", True
        ):
            self._init_local_transports()
        self._alias_digests = []
        self._defer_verdict = defer_all
        self.world_coordinator = optimizer.ctx.coordinator
        self.window_limit = _WINDOW_BUDGET
        self.round_limit = self.window_limit
        self.windows: list[Window] = []
        self.locations: dict[str, tuple[int, int]] = {}
        self._state = _StreamState.UNARMED
        self._current = -1
        self._staging_domain = None
        self._host: Tensor | None = None
        self._canonical: Tensor | None = None
        self._send: Tensor | None = None
        self._receive: Tensor | None = None
        self._legacy: BinaryIO | None = None
        self._legacy_order = False
        self.schedule: list[TransferEvent | WorldVerifyEvent] = []
        self.event_pos = 0
        self._aborted = False
        self._world_verify_pending = False
        self._mismatch: ValueError | None = None
        self._validation_error: Exception | None = None

    def _project_windows(self, global_windows):
        _project_all_windows(
            global_windows, self.fields, self._verifies, self.windows, self.locations
        )

    def _init_local_transports(self):
        local = Transport(None, torch.device("cpu"), 0, 1, None)
        for field in self.global_fields.values():
            self.transports.setdefault(field.domain, local)

    def _gdcp_prepare_order(self, tensor_ids):
        if self._state is not _StreamState.UNARMED:
            raise RuntimeError("cannot reorder an armed Megatron optimizer accessor")
        if (
            len(tensor_ids) != len(self.global_fields)
            or set(tensor_ids) != self.global_fields.keys()
            or not self.fields.keys() <= self.global_fields.keys()
        ):
            raise ValueError("invalid Megatron optimizer tensor order")

        # Window boundaries must be the same before projecting participation
        # onto ranks. A skipped owner still separates two global windows.
        global_windows, _, _ = _window_plan(
            tensor_ids,
            self.global_fields,
            self.optimizer.verify_key if self.loading else lambda _: (),
            self.window_limit,
            self.round_limit,
        )
        self.windows, self.locations = [], {}
        self._project_windows(global_windows)

        self._world_verify_pending = self.loading and self.optimizer.has_aliased
        self._legacy_order = self._defer_verdict or (
            self._world_verify_pending
            and self.optimizer.legacy_order(tensor_ids, self.global_fields)
        )
        events = [
            TransferEvent(
                window,
                self.transports[
                    "vocab" if window.transport == "vocab" else window.domain
                ],
            )
            for window in self.windows
        ]
        if self._world_verify_pending:
            self.schedule = [event for event in events if event.window.verifies]
            self.schedule.append(WorldVerifyEvent())
            self.schedule.extend(event for event in events if not event.window.verifies)
        else:
            self.schedule = list(events)

    def replica_stream(self, names):
        global_fields = {
            key: info for key, info in self.global_fields.items() if info.name in names
        }
        fields = {
            key: info for key, info in self.fields.items() if key in global_fields
        }
        stream = StreamingMegatronOptimizerAccessor(
            self.optimizer, fields, self.request, global_fields=global_fields
        )
        stream._gdcp_prepare_order(list(global_fields))
        return stream

    def _collect_canonical_digests(self):
        report = {}
        for index, window in enumerate(self.windows):
            self._advance(index)
            assert self._canonical is not None
            _record_window_digests(
                window, self.fields, self.locations, self._canonical, report
            )
        self._gdcp_drain()
        return report

    def canonical_digests(self):
        try:
            return self._collect_canonical_digests()
        except BaseException:
            self._gdcp_abort()
            raise

    def _verifies(self, field):
        # Vocabulary aliases are verified locally in canonical space before replay.
        return (
            self.loading and not self._defer_verdict and self.optimizer.is_alias(field)
        )

    def _gdcp_arm(self):
        if self._state is not _StreamState.UNARMED or len(self.locations) != len(
            self.fields
        ):
            raise RuntimeError(
                "Megatron optimizer accessor needs an unarmed tensor order"
            )
        self.event_pos = 0
        self._state = _StreamState.ARMED

    def _gdcp_disarm(self):
        if self._state is _StreamState.ARMED:
            self._state = _StreamState.UNARMED

    def _settle(self):
        self._state = _StreamState.SETTLED
        self._host = self._canonical = self._send = self._receive = None
        self._alias_digests.clear()
        if self._legacy is not None:
            legacy, self._legacy = self._legacy, None
            legacy.close()

    def _next_event(self):
        self.event_pos += 1

    def _gdcp_abort(self):
        if self._state is not _StreamState.ARMED:
            return
        self._aborted = True
        try:
            _abort_stream_schedule(
                self.schedule,
                lambda: self.event_pos,
                self._next_event,
                self.optimizer.ctx.world_size,
                self.world_coordinator,
            )
        finally:
            self._settle()

    def _gdcp_drain(self):
        if self._state is not _StreamState.ARMED:
            return
        if self._aborted:
            raise RuntimeError("another rank aborted Megatron optimizer streaming")
        self._advance(len(self.windows))
        if self._world_verify_pending:
            self._verify_alias_digests()
            self._vote_verification()
        if self._legacy_order:
            self._replay_legacy(self._legacy)
        assert self.event_pos == len(self.schedule)
        self._settle()

    def _gdcp_pause(self):
        """Keep the current window live across HF component switches."""

    def finish(self):
        self._gdcp_drain()

    def _gdcp_take_validation_error(self):
        error, self._validation_error = self._validation_error, None
        return error

    def _vote_verification(self):
        assert isinstance(self.schedule[self.event_pos], WorldVerifyEvent)
        valid = self._mismatch is None
        if self.optimizer.ctx.world_size > 1:
            assert self.world_coordinator is not None
            valid = self.world_coordinator.vote(valid)
        self._next_event()
        self._world_verify_pending = False
        if not valid:
            error = self._mismatch or RuntimeError(
                "another rank failed during Megatron optimizer FP32 main_param validation"
            )
            self._validation_error = error
            self._aborted = True
            self._settle()
            raise error

    def _advance(self, target):
        while self._current < target:
            self._close_window()
            self._current += 1
            self._open_window()

    def _close_window(self):
        if self.loading and self._canonical is not None:
            self._flush_window(self._canonical)
        self._canonical = None

    def _flush_window(self, canonical):
        window = self.windows[self._current]
        if self._legacy_order and not window.verifies:
            self._flush_legacy_window(window, canonical)
            return
        self._exchange(window, canonical)

    def _flush_legacy_window(self, window, canonical):
        if self._defer_verdict:
            self._digest_alias_window(window, canonical)
        if window.rounds:
            self._stage_legacy(canonical)

    def _digest_alias_key(self, key, canonical):
        field = self.fields.get(key)
        if field is None or not self.optimizer.is_alias(field) or not field.local_size:
            return
        _, start = self.locations[key]
        model_offset = self.optimizer.alias_model_offset(field)
        _append_alias_digests(
            field, start, model_offset, self.round_limit, canonical, self._alias_digests
        )

    def _digest_alias_window(self, window, canonical):
        for key in window.keys:
            self._digest_alias_key(key, canonical)

    def _verify_alias_digests(self):
        if self._mismatch is not None:
            return
        mismatch = next(
            (
                name
                for name, offset, count, digest in self._alias_digests
                if _shard_digest(
                    self.optimizer.staged_model(name).view(-1).narrow(0, offset, count)
                )
                != digest
            ),
            None,
        )
        if mismatch is not None:
            self._master_mismatch(mismatch)

    def _open_window(self):
        if self._current == len(self.windows):
            return
        window = self.windows[self._current]
        if (
            self._world_verify_pending
            and not self._legacy_order
            and not window.verifies
        ):
            self._vote_verification()
        self._canonical = self._window_buffer(window)
        if not self.loading:
            self._exchange(window, self._canonical)

    def _window_buffer(self, window):
        # One allocation covers every projected window, including legacy replay
        # and windows of different dtypes. Empty participants need no padding.
        if self._host is None:
            size = max(w.local_size * w.dtype.itemsize for w in self.windows)
            pin = any(t.device.type == "cuda" for t in self.transports.values()) or any(
                tensor.is_cuda
                for shard in self.optimizer.local.values()
                for tensor in shard.fields.values()
            )
            self._host = torch.empty(
                size, dtype=torch.uint8, device="cpu", pin_memory=pin
            )
        return self._host[: window.local_size * window.dtype.itemsize].view(
            window.dtype
        )

    def _stage_legacy(self, canonical):
        if self._legacy is None:
            spool_dir = os.environ.get("GDCP_MEGATRON_SPOOL_DIR") or None
            self._legacy = TemporaryFile(buffering=0, dir=spool_dir)
        data = memoryview(canonical.view(torch.uint8).numpy())
        _write_all_bytes(self._legacy, data, "staging legacy Megatron optimizer window")

    def _replay_legacy(self, legacy):
        if legacy is not None:
            legacy.seek(0)
        for window in (item for item in self.windows if not item.verifies):
            self._replay_one_legacy_window(legacy, window)

    def _replay_one_legacy_window(self, legacy, window):
        if window.rounds:
            assert legacy is not None
            self._canonical = self._read_legacy_window(legacy, window)
        self._exchange(window, self._canonical)
        self._canonical = None

    def _read_legacy_window(self, legacy, window):
        canonical = self._window_buffer(window)
        data = memoryview(canonical.view(torch.uint8).numpy())
        _read_all_bytes(legacy, data, "restoring legacy Megatron optimizer window")
        return canonical

    def _field_bytes(self, key):
        if self._aborted:
            raise RuntimeError("another rank aborted Megatron optimizer streaming")
        if self._state is not _StreamState.ARMED:
            raise RuntimeError("Megatron optimizer accessor is not armed")
        index, start = self.locations[key]
        if index < self._current:
            raise ValueError(f"{key}: optimizer window was already flushed")
        field = self.fields[key]
        self._advance(index)
        assert self._canonical is not None
        return self._canonical.narrow(0, start, field.local_size).view(torch.uint8)

    def _buffer(self, rng):
        key = rng.global_tensor_id
        offset = self.request.local_offset(key, rng.global_tensor_offset, rng.size)
        size = self.fields[key].local_size * self.fields[key].dtype.itemsize
        if offset < 0 or offset + rng.size > size:
            raise ValueError(f"{key}: range is outside the canonical optimizer shard")
        return self._field_bytes(key).narrow(0, offset, rng.size)

    def _field_tile(self, key, local, width, counts, packed):
        # Each field is wholly within one canonical window. Narrow to that
        # field first so a tile can never address a neighbour in the window.
        view = _byte_view(self._field_bytes(key), local[0], width, counts, local[1])
        _copy_bytes(view, packed, self.loading)
        return Ok(None)

    def _access(self, global_range, callback, *, loading):
        if self.loading != loading:
            return Err(
                InvalidArgumentError(
                    "global_range", "invalid Megatron optimizer access mode"
                )
            )
        try:
            data = self._buffer(global_range)
            return callback(data.data_ptr(), data.numel())
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))

    def _transfers(self, window):
        for key in window.keys:
            yield from self.optimizer.transfers(
                key, self.global_fields[key], self.loading
            )

    @torch.no_grad()
    def _exchange(self, window, canonical):
        event = self.schedule[self.event_pos]
        assert isinstance(event, TransferEvent) and event.window is window
        transport = event.transport
        domain = "vocab" if window.transport == "vocab" else window.domain
        if self._staging_domain != domain:
            self._staging_domain = domain
            self._send = self._receive = None
        if window.rounds == 0:
            self._next_event()
            return
        if transport.size == 1:
            self._next_event()
            self._exchange_local(window, canonical)
            return
        guard = (
            torch.cuda.device(transport.device)
            if transport.device.type == "cuda"
            else nullcontext()
        )
        with guard:
            self._exchange_peers(event, canonical)
        if window.transport == "vocab":
            self._exchange_vote(transport)
            self._next_event()

    def _exchange_local(self, window, canonical):
        limit = max(1, self.round_limit // window.dtype.itemsize)
        for item in chain.from_iterable(_batches(self._transfers(window), limit)):
            self._unpack(item, self._input(item, canonical), canonical)

    @staticmethod
    def _staging_buffer(buffer, size, dtype, device):
        if (
            buffer is None
            or buffer.numel() < size
            or buffer.dtype != dtype
            or buffer.device != device
        ):
            return torch.empty(size, dtype=dtype, device=device)
        return buffer

    def _exchange_peers(self, event, canonical):
        rank, device = event.transport.rank, event.transport.device
        window = event.window
        transfers = list(self._transfers(window))
        local, remote, largest_local = _split_transfers(transfers, rank)
        limit = max(1, self.round_limit // window.dtype.itemsize)
        sends = sum(t.count for t in remote if t.sender == rank)
        receives = sum(t.count for t in remote if t.receiver == rank)
        self._send = self._staging_buffer(
            self._send, min(limit, sends), window.dtype, device
        )
        self._receive = self._staging_buffer(
            self._receive, min(limit, receives), window.dtype, device
        )
        for direct, peers, last in _peer_batches(
            window, transfers, rank, limit, local, remote, largest_local
        ):
            self._exchange_round(event, peers, canonical, direct, last)

    def _exchange_round(self, event, batch, canonical, local, last):
        transport = event.transport
        direct = [(item, self._input(item, canonical)) for item in local]
        packed = None
        if batch:
            packed = _pack_exchange(
                transport,
                batch,
                lambda item: self._input(item, canonical),
                self._send,
                self._receive,
            )
        self._exchange_vote(transport)
        if packed is not None:
            _exchange_packed(transport, packed)
        # Advance before fallible unpacking so an abort votes at the next
        # rendezvous. Vocabulary events have their own final verdict.
        self._next_round(event.window, last)
        for item, payload in direct:
            self._unpack(item, payload, canonical)
        if packed is not None:
            _unpack_exchange(
                packed, lambda item, payload: self._unpack(item, payload, canonical)
            )

    def _next_round(self, window, last):
        if last and window.transport != "vocab":
            self._next_event()

    def _exchange_vote(self, transport):
        if transport.coordinator is not None and not transport.coordinator.vote(True):
            # All peers saw the same failed vote and skip the rest of this event.
            self._next_event()
            self._aborted = True
            raise RuntimeError("another rank aborted Megatron optimizer streaming")

    def _input(self, item, canonical):
        if self.loading:
            _, start = self.locations[item.key]
            return canonical.narrow(0, start + item.input_offset, item.count)
        field = self.fields[item.key]
        tensor = self.optimizer.local[field.name].fields[field.field].detach().view(-1)
        return tensor.narrow(0, item.input_offset, item.count)

    def _unpack(self, item, payload, canonical):
        if not self.loading:
            _, start = self.locations[item.key]
            canonical.narrow(0, start + item.output_offset, item.count).copy_(payload)
            return
        field = self.fields[item.key]
        if self.optimizer.is_alias(field) and not self._defer_verdict:
            self._compare_master(field, item, payload)
        if self.optimizer.is_alias(field):
            return
        target = self.optimizer.target(field).view(-1)
        target.narrow(0, item.output_offset, item.count).copy_(payload)

    def _compare_master(self, field, item, payload):
        shard = self.optimizer.local[field.name]
        target = shard.master.view(-1).narrow(0, item.output_offset, item.count)
        if self._mismatch is None and not torch.equal(
            payload.to(target.device).view(torch.int32), target.view(torch.int32)
        ):
            self._master_mismatch(field.name)

    def _master_mismatch(self, name):
        self._mismatch = ValueError(
            f"{name}: checkpoint FP32 model and optimizer main_param disagree"
        )


class ReplicatedMegatronOptimizerAccessor(_OptimizerAccessor):
    """Serve local FP32 ranges and validate all aliases before mutable writes."""

    def __init__(self, optimizer, fields, request, *, global_fields):
        self.optimizer = optimizer
        self.fields = fields
        self.request = request
        self.global_fields = global_fields
        self.loading = request.mode == "load"
        self.world_coordinator = optimizer.ctx.coordinator
        self._state = _StreamState.UNARMED
        self._prepared = False
        self._verify_event: WorldVerifyEvent | None = None
        self._legacy_order = False
        self._legacy: BinaryIO | None = None
        self._staged: list[tuple[str, int, int]] = []
        self._mismatch: ValueError | None = None
        self._validation_error: Exception | None = None
        width = torch.float32.itemsize
        self._chunk_bytes = max(1, _WINDOW_BUDGET // width) * width

    def _gdcp_prepare_order(self, tensor_ids):
        if self._state is not _StreamState.UNARMED:
            raise RuntimeError("cannot reorder an armed Megatron optimizer accessor")
        if (
            len(tensor_ids) != len(self.global_fields)
            or set(tensor_ids) != self.global_fields.keys()
        ):
            raise ValueError("invalid Megatron optimizer tensor order")
        self._prepared = True
        if self.loading and self.optimizer.has_aliased:
            self._verify_event = WorldVerifyEvent()
            self._legacy_order = self.optimizer.legacy_order(
                tensor_ids, self.global_fields
            )

    def _gdcp_arm(self):
        if self._state is not _StreamState.UNARMED or not self._prepared:
            raise RuntimeError(
                "Megatron optimizer accessor needs an unarmed tensor order"
            )
        self._state = _StreamState.ARMED

    def _gdcp_disarm(self):
        if self._state is _StreamState.ARMED:
            self._state = _StreamState.UNARMED

    def _gdcp_pause(self):
        """Keep verification and spooled ranges live across HF component switches."""

    def _settle(self):
        self._state = _StreamState.SETTLED
        self._staged.clear()
        if self._legacy is not None:
            legacy, self._legacy = self._legacy, None
            legacy.close()

    def _gdcp_abort(self):
        if self._state is not _StreamState.ARMED:
            return
        try:
            self._vote_abort()
        finally:
            self._verify_event = None
            self._settle()

    def _vote_abort(self):
        if self._verify_event is not None and self.optimizer.ctx.world_size > 1:
            assert self.world_coordinator is not None
            self.world_coordinator.vote(False)

    def _verify(self):
        valid = self._mismatch is None
        if self.optimizer.ctx.world_size > 1:
            assert self.world_coordinator is not None
            valid = self.world_coordinator.vote(valid)
        self._verify_event = None
        if not valid:
            error = self._mismatch or RuntimeError(
                "another rank failed during Megatron optimizer FP32 main_param validation"
            )
            self._validation_error = error
            self._settle()
            raise error

    def _gdcp_take_validation_error(self):
        error, self._validation_error = self._validation_error, None
        return error

    def _gdcp_drain(self):
        if self._state is not _StreamState.ARMED:
            return
        if self._verify_event is not None:
            self._verify()
        if self._legacy is not None:
            self._replay(self._legacy)
        self._settle()

    def finish(self):
        self._gdcp_drain()

    def _bytes(self, field):
        tensor = (
            self.optimizer.target(field)
            if self.loading
            else self.optimizer.local[field.name].fields[field.field]
        )
        if not tensor.is_contiguous():
            raise ValueError(
                f"{field.name}.{field.field}: non-contiguous optimizer tensor"
            )
        return _flat_bytes(tensor.detach())

    def _spool(self, key, offset, host):
        if self._legacy is None:
            spool_dir = os.environ.get("GDCP_MEGATRON_SPOOL_DIR") or None
            self._legacy = TemporaryFile(buffering=0, dir=spool_dir)
        _write_all_bytes(
            self._legacy,
            memoryview(host.numpy()),
            "staging legacy Megatron optimizer range",
        )
        self._staged.append((key, offset, host.numel()))

    def _replay_entry(self, legacy, key, offset, size):
        dst = self._bytes(self.fields[key]).narrow(0, offset, size)
        host = (
            dst
            if dst.device.type == "cpu"
            else torch.empty(size, dtype=torch.uint8, device="cpu")
        )
        _read_all_bytes(
            legacy,
            memoryview(host.numpy()),
            "restoring legacy Megatron optimizer range",
        )
        if host is not dst:
            dst.copy_(host)

    def _replay(self, legacy):
        legacy.seek(0)
        for key, offset, size in self._staged:
            self._replay_entry(legacy, key, offset, size)

    def _compare(self, field, data, host):
        if self._mismatch is not None:
            return
        left = data.to("cpu")
        # The planner normally supplies element-aligned ranges.
        if (
            left.numel() % torch.float32.itemsize
            == left.storage_offset() % torch.float32.itemsize
            == 0
        ):
            left, host = left.view(torch.int32), host.view(torch.int32)
        if not torch.equal(left, host):
            self._mismatch = ValueError(
                f"{field.name}: checkpoint FP32 model and optimizer main_param disagree"
            )

    def _access_staged_chunk(self, key, pos, size, callback):
        host = torch.empty(size, dtype=torch.uint8, device="cpu")
        result = callback(host.data_ptr(), size)
        if type(result) is Err:
            return result
        self._spool(key, pos, host)
        return None

    def _access_chunk(
        self, key, field, flat, pos, size, callback, loading, alias, staging
    ):
        if staging:
            return self._access_staged_chunk(key, pos, size, callback)
        assert flat is not None
        data = flat.narrow(0, pos, size)
        host = (
            torch.empty(size, dtype=torch.uint8, device="cpu")
            if loading and (alias or data.device.type != "cpu")
            else data.to("cpu")
        )
        result = callback(host.data_ptr(), size)
        if type(result) is Err:
            return result
        if alias:
            self._compare(field, data, host)
        elif loading and data.device.type != "cpu":
            data.copy_(host)
        return None

    def _field_tile(self, key, local, width, counts, packed):
        field = self.fields[key]
        alias = self.loading and self.optimizer.is_alias(field)
        if packed.size > self._chunk_bytes:
            return NotImplemented
        pending = self.loading and not alias and self._verify_event is not None
        # The legacy spool records single local ranges before the alias vote.
        if pending and self._legacy_order:
            return NotImplemented
        if pending:
            self._verify()
        flat = self._bytes(field).narrow(0, 0, field.local_size * field.dtype.itemsize)
        view = _byte_view(flat, local[0], width, counts, local[1])
        if not alias:
            _copy_bytes(view, packed, self.loading)
        elif self._mismatch is None and not np.array_equal(view.cpu().numpy(), packed):
            self._mismatch = ValueError(
                f"{field.name}: checkpoint FP32 model and optimizer main_param disagree"
            )
        return Ok(None)

    def _access_impl(self, rng, callback, loading):
        if self._state is not _StreamState.ARMED or self.loading != loading:
            raise RuntimeError("invalid Megatron optimizer access mode")
        key = rng.global_tensor_id
        field = self.fields[key]
        offset = self.request.local_offset(key, rng.global_tensor_offset, rng.size)
        if offset < 0 or offset + rng.size > field.local_size * field.dtype.itemsize:
            raise ValueError(f"{key}: range is outside the replicated optimizer tensor")
        alias = loading and self.optimizer.is_alias(field)
        staging = loading and not alias and self._verify_event is not None
        if staging and not self._legacy_order:
            self._verify()
            staging = False
        # A legacy mutable range must avoid even requesting a live slot.
        flat = None if staging else self._bytes(field)
        err = next(
            (
                result
                for start in range(0, rng.size, self._chunk_bytes)
                if (
                    result := self._access_chunk(
                        key,
                        field,
                        flat,
                        offset + start,
                        min(self._chunk_bytes, rng.size - start),
                        callback,
                        loading,
                        alias,
                        staging,
                    )
                )
                is not None
            ),
            None,
        )
        return Ok(None) if err is None else err

    def _access(self, rng, callback, *, loading):
        try:
            return self._access_impl(rng, callback, loading)
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))


_NONNEG_NUMBER_OPTIONS = frozenset({"lr", "eps", "weight_decay", "lr_mult", "wd_mult"})
_OPT_NONNEG_NUMBER_OPTIONS = frozenset(
    {"min_lr", "max_lr", "initial_lr", "start_wd", "end_wd"}
)
_BOOL_OPTIONS = frozenset(
    {
        "amsgrad",
        "capturable",
        "maximize",
        "differentiable",
        "decoupled_weight_decay",
        "bias_correction",
        "default_config",
        "is_expert_parallel",
        "is_decoupled_lr",
        "is_embedding",
        "use_decoupled_grad",
    }
)
_OPT_BOOL_OPTIONS = frozenset({"foreach", "fused"})
_OPT_STR_OPTIONS = frozenset({"name", "optimizer"})
_CORE_ADAM_OPTIONS = ("lr", "betas", "eps", "weight_decay")


def _is_nonneg_number(value) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _validate_group_option(key: str, value) -> None:
    if key in _NONNEG_NUMBER_OPTIONS:
        if not _is_nonneg_number(value):
            raise ValueError(f"invalid Megatron optimizer group option {key}")
        return
    if key in _OPT_NONNEG_NUMBER_OPTIONS:
        if value is not None and not _is_nonneg_number(value):
            raise ValueError(f"invalid Megatron optimizer group option {key}")
        return
    if key == "betas":
        valid = (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(
                type(item) in (int, float) and isfinite(item) and 0.0 <= item < 1.0
                for item in value
            )
        )
        if not valid:
            raise ValueError("invalid Megatron optimizer group option betas")
        return
    if key in _BOOL_OPTIONS:
        if type(value) is not bool:
            raise ValueError(f"invalid Megatron optimizer group option {key}")
        return
    if key in _OPT_BOOL_OPTIONS:
        if value is not None and type(value) is not bool:
            raise ValueError(f"invalid Megatron optimizer group option {key}")
        return
    if key in _OPT_STR_OPTIONS:
        if value is not None and not isinstance(value, str):
            raise ValueError(f"invalid Megatron optimizer group option {key}")
        return
    if key == "step" and value is not None and not _is_nonneg_number(value):
        raise ValueError("invalid Megatron optimizer group option step")


def _validate_group_values(group: dict[str, Any]) -> None:
    for key, value in group.items():
        if key != "params":
            _validate_group_option(key, value)


def _record_group_members(names, position, by_name):
    for name in names:
        if name in by_name:
            raise ValueError(f"{name}: duplicate Megatron optimizer group membership")
        by_name[name] = position


def _index_child_groups(child, slice_groups, by_name, by_index):
    for index, group in enumerate(slice_groups):
        if (
            not isinstance(group, dict)
            or not isinstance(names := group.get("params"), list)
            or any(not isinstance(name, str) for name in names)
            or group.keys() - _GROUP_OPTIONS - {"params"}
        ):
            raise ValueError("invalid Megatron optimizer param_groups")
        _portable(group)
        _validate_group_values(group)
        position = (child, index)
        by_index[position] = group
        _record_group_members(names, position, by_name)


def _index_groups(groups, counts):
    if (
        not isinstance(counts, list)
        or any(type(count) is not int or count < 0 for count in counts)
        or not isinstance(groups, list)
        or sum(counts) != len(groups)
    ):
        raise ValueError("invalid Megatron optimizer group_counts or param_groups")
    by_name, by_index = {}, {}
    offset = 0
    for child, count in enumerate(counts):
        _index_child_groups(child, groups[offset : offset + count], by_name, by_index)
        offset += count
    return by_name, by_index


def _training_options(group, *, te=False):
    return {
        key: value
        for key, value in group.items()
        if key not in ("params", "is_expert_parallel") and not (te and key == "step")
    }


def _validate_scaler_entry(child, key, saved_val, target_val, live_val):
    if isinstance(live_val, Tensor):
        if type(saved_val) not in (int, float, bool) or (
            type(saved_val) is float and not isfinite(saved_val)
        ):
            raise ValueError(
                f"Megatron optimizer target child {child} has invalid grad scaler value for {key}"
            )
        try:
            torch.full(live_val.shape, saved_val, dtype=live_val.dtype, device="cpu")
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible grad scaler value for {key}"
            ) from exc
        return
    ref = target_val if live_val is None else live_val
    if ref is None:
        return
    if type(ref) is bool:
        ok = type(saved_val) is bool
    elif type(ref) in (int, float):
        ok = type(saved_val) in (int, float) and isfinite(saved_val)
    elif isinstance(ref, str):
        ok = isinstance(saved_val, str)
    else:
        ok = type(saved_val) is type(ref)
    if not ok:
        raise ValueError(
            f"Megatron optimizer target child {child} has invalid grad scaler value for {key}"
        )


def _validate_scaler_state(child, saved, target_scaler, live_scaler):
    if (saved is None) != (target_scaler is None) or (
        saved is not None and saved.keys() != target_scaler.keys()
    ):
        raise ValueError(
            f"Megatron optimizer target child {child} has incompatible grad scaler structure"
        )
    if saved is None:
        return
    live_state = live_scaler.state_dict() if live_scaler is not None else {}
    for key, value in saved.items():
        _validate_scaler_entry(
            child, key, value, target_scaler[key], live_state.get(key)
        )


def _validate_source_schema(schema, sources, counts):
    classes, scalers = schema.get("classes"), schema.get("grad_scalers")
    if (
        not isinstance(classes, list)
        or len(classes) != len(counts)
        or any(
            name not in ("Adam", "AdamW", "TEFusedAdam", "TEFusedAdamW")
            for name in classes
        )
        or not isinstance(scalers, list)
        or len(scalers) != len(counts)
        or any(
            scaler is not None and not isinstance(scaler, dict) for scaler in scalers
        )
    ):
        raise ValueError("invalid Megatron optimizer classes or grad_scalers")
    _portable(scalers)
    encodings = schema.get("encodings", [None] * len(classes))
    if not isinstance(encodings, list) or len(encodings) != len(classes):
        raise ValueError("invalid Megatron optimizer encodings")
    source_clocks = _validate_source_clocks(sources, classes)
    _validate_source_encodings(classes, encodings)
    return classes, scalers, encodings, source_clocks


def _validate_source_clocks(sources, classes):
    source_clocks = {}
    for position, source in sources.items():
        if classes[position[0]] not in _TE_CLASSES:
            continue
        if "step" not in source or source.keys() - _TE_GROUP_OPTIONS - {"params"}:
            raise ValueError("invalid TE FusedAdam optimizer group options or clock")
        step = _te_group_clock(source["step"])
        if step is not None and not source["params"]:
            raise ValueError(
                "invalid TE FusedAdam optimizer clock for empty logical group"
            )
        source_clocks[position] = step
    return source_clocks


def _validate_source_encodings(classes, encodings):
    for cls, encoding in zip(classes, encodings, strict=True):
        if cls not in _TE_CLASSES and encoding is not None:
            raise ValueError("invalid PyTorch Adam optimizer encoding")
        if cls not in _TE_CLASSES:
            continue
        valid = (
            isinstance(encoding, dict)
            and encoding.keys()
            == {
                "master_weights",
                "store_param_remainders",
                "exp_avg_dtype",
                "exp_avg_sq_dtype",
            }
            and type(encoding["master_weights"]) is bool
            and type(encoding["store_param_remainders"]) is bool
            and all(
                encoding[field] in ("F32", "BF16")
                for field in ("exp_avg_dtype", "exp_avg_sq_dtype")
            )
        )
        if not valid:
            raise ValueError("invalid TE FusedAdam optimizer encoding")


def _resolve_upstream_groups(
    position,
    target,
    te,
    empty_sources,
    counts,
    target_counts,
    classes,
    target_classes,
    options,
):
    child, group = position
    if (
        position in empty_sources
        and counts == target_counts
        and classes == target_classes
    ):
        return {position}
    upstream = {
        origin
        for origin in empty_sources
        if classes[origin[0]] == target_classes[child]
        and options[origin] == _training_options(target, te=te)
    }
    if len(upstream) != 1:
        raise ValueError(
            f"Megatron optimizer target child {child} group {group} has no unambiguous saved empty group"
        )
    return upstream


def _resolve_te_step(child, group, upstream, source_clocks):
    steps = {source_clocks[origin] for origin in upstream}
    if len(steps) != 1:
        raise ValueError(
            f"TE FusedAdam target child {child} group {group} has conflicting saved group clocks"
        )
    return steps.pop()


def _resolve_child_origins(
    child, origins, counts, target_counts, classes, target_classes
):
    if origins:
        return origins
    if counts != target_counts or classes != target_classes:
        raise ValueError(f"Megatron optimizer target child {child} has no saved groups")
    return {child}


def _check_merged_options(child, group, upstream, options, target):
    first = options[min(upstream)]
    for other in upstream:
        changed = {
            key
            for key in first.keys() | options[other].keys()
            if key not in first
            or key not in options[other]
            or first[key] != options[other][key]
        }
        if changed:
            raise ValueError(
                f"Megatron optimizer target child {child} group {group} has conflicting saved options: "
                + ", ".join(sorted(changed))
            )
    missing = [key for key in _CORE_ADAM_OPTIONS if key in target and key not in first]
    if missing:
        raise ValueError(
            f"Megatron optimizer target child {child} group {group} is missing required option {missing[0]}"
        )
    return first


def _match_saved_groups(
    groups, schema, target_groups, target_schema, local_scalers, live_scalers=None
):
    counts = schema.get("group_counts")
    target_counts, target_classes = (
        target_schema["group_counts"],
        target_schema["classes"],
    )
    source_names, sources = _index_groups(groups, counts)
    target_names, targets = _index_groups(target_groups, target_counts)
    if (
        source_names.keys() != target_names.keys()
        or source_names.keys() != schema["parameters"].keys()
    ):
        raise ValueError("Megatron optimizer param_groups membership differs")
    classes, scalers, encodings, source_clocks = _validate_source_schema(
        schema, sources, counts
    )
    target_encodings = target_schema.get("encodings", [None] * len(target_classes))
    empty_sources = {
        position for position, group in sources.items() if not group["params"]
    }
    options = {
        position: _training_options(group, te=classes[position[0]] in _TE_CLASSES)
        for position, group in sources.items()
    }
    matched_groups: list[list[dict[str, Any]]] = [[] for _ in target_counts]
    feeds = [set() for _ in target_counts]
    settings_by_name = {}
    for position, target in targets.items():
        child, group = position
        te = target_classes[child] in _TE_CLASSES
        members = target["params"]
        upstream = {source_names[name] for name in members}
        if not upstream:
            upstream = _resolve_upstream_groups(
                position,
                target,
                te,
                empty_sources,
                counts,
                target_counts,
                classes,
                target_classes,
                options,
            )
        if any(classes[origin[0]] != target_classes[child] for origin in upstream):
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible saved optimizer class"
            )
        if any(encodings[origin[0]] != target_encodings[child] for origin in upstream):
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible saved optimizer encoding"
            )
        first = _check_merged_options(child, group, upstream, options, target)
        matched = {**first, "params": members}
        if te:
            matched["step"] = _resolve_te_step(child, group, upstream, source_clocks)
        matched_groups[child].append(matched)
        settings_by_name.update(dict.fromkeys(members, matched))
        feeds[child].update(origin[0] for origin in upstream)

    matched_scalers = []
    live_list = (
        [None] * len(local_scalers) if live_scalers is None else list(live_scalers)
    )
    for child, (origins, target_scaler, live_scaler) in enumerate(
        zip(feeds, local_scalers, live_list, strict=True)
    ):
        origins = _resolve_child_origins(
            child, origins, counts, target_counts, classes, target_classes
        )
        if any(classes[origin] != target_classes[child] for origin in origins):
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible saved optimizer class"
            )
        if any(encodings[origin] != target_encodings[child] for origin in origins):
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible saved optimizer encoding"
            )
        saved = scalers[min(origins)]
        if any(scalers[origin] != saved for origin in origins):
            raise ValueError(
                f"Megatron optimizer target child {child} has conflicting saved grad_scaler states"
            )
        _validate_scaler_state(child, saved, target_scaler, live_scaler)
        matched_scalers.append(saved)

    return (
        matched_groups,
        matched_scalers,
        settings_by_name,
        {name: position[0] for name, position in target_names.items()},
    )


def _check_saved_te_fields(name, record, target, encoding):
    role = target.get("master")
    fields = record["fields"]
    moments = {key: encoding[f"{key}_dtype"] for key in _MOMENTS}
    if role is None:
        valid = fields == {_MASTER: "F32"} or fields == {_MASTER: "F32", **moments}
    else:
        valid = not fields or fields == {role["field"]: role["dtype"], **moments}
    if not valid or record["step"] is not None or record.get("master") != role:
        raise ValueError(
            f"{name}: invalid saved TE FusedAdam optimizer fields or master encoding"
        )


def _check_saved_fields(parameters, target_schema, settings_by_name, child_by_name):
    child_steps = {}
    targets = target_schema["parameters"]
    for name, record in parameters.items():
        if (
            not isinstance(record, dict)
            or "step" not in record
            or not isinstance(record.get("fields"), dict)
        ):
            raise ValueError(f"{name}: invalid saved Megatron optimizer fields")
        step, fields = record["step"], record["fields"]
        child = child_by_name[name]
        target = targets[name]
        if target_schema["classes"][child] in _TE_CLASSES:
            _check_saved_te_fields(
                name, record, target, target_schema["encodings"][child]
            )
            continue
        if step is not None:
            _check_child_step(name, child_by_name[name], step, child_steps)
        expected = {_MASTER}
        if step is not None:
            expected |= _MOMENTS
        if step is not None and settings_by_name[name].get("amsgrad"):
            expected.add("max_exp_avg_sq")
        target_fields = targets[name]["fields"]
        assert isinstance(target_fields, dict)
        dtype = target_fields[_MASTER]
        if fields.keys() != expected or any(code != dtype for code in fields.values()):
            raise ValueError(f"{name}: invalid saved Megatron optimizer fields")


def _check_child_step(name, child, step, child_steps):
    if type(step) not in (int, float) or not isfinite(step) or step < 0:
        raise ValueError(f"{name}: invalid saved Megatron optimizer step")
    if child_steps.setdefault(child, step) != step:
        raise ValueError(f"{name}: inconsistent saved Megatron optimizer child step")


def _moment_slot(master, target):
    if (
        isinstance(target, Tensor)
        and target.shape == master.shape
        and target.dtype == master.dtype
        and target.device == master.device
        and target.is_contiguous()
    ):
        return target
    return torch.empty_like(master)


def _step_slot(master, step, group):
    device = (
        master.device
        if master.device.type != "meta"
        and (group.get("capturable") or group.get("fused"))
        else torch.device("cpu")
    )
    dtype = (
        torch.float64
        if not group.get("fused") and torch.get_default_dtype() == torch.float64
        else torch.float32
    )
    if (
        isinstance(step, Tensor)
        and step.ndim == 0
        and step.dtype == dtype
        and step.device == device
    ):
        return step
    return torch.empty((), device=device, dtype=dtype)


def _shard_digest(tensor):
    digest = sha256()
    flat = tensor.detach().view(-1)
    width = max(1, _WINDOW_BUDGET // tensor.element_size())
    for start in range(0, flat.numel(), width):
        host = flat[start : start + width].to("cpu")
        digest.update(_flat_bytes(host).numpy())
    return digest.digest()


def _check_replica_digests(reports, expected):
    first = {}
    counts = Counter()
    for key, digest in chain.from_iterable(peer.items() for peer in reports):
        counts[key] += 1
        if first.setdefault(key, digest) != digest:
            name, field, *_ = key
            raise ValueError(
                f"Megatron optimizer replica differs for state.{name}.{field}"
            )
    if counts != expected:
        name, field, *_ = next(
            key
            for key in counts.keys() | expected.keys()
            if counts[key] != expected.get(key, 0)
        )
        raise ValueError(
            f"Megatron optimizer replica participant count differs for state.{name}.{field}"
        )


def _restore_group_options(group, saved, *, te):
    options = dict(saved)
    options.pop("params")
    options.pop("is_expert_parallel", None)
    if te:
        step = options.pop("step")
        if step is None:
            group.pop("step", None)
        else:
            group["step"] = step
    if "betas" in options:
        options["betas"] = tuple(options["betas"])
    group.update(options)


def _restore_child(child, groups, scaler_state, *, te=False):
    for group, saved in zip(child.optimizer.param_groups, groups, strict=True):
        _restore_group_options(group, saved, te=te)
    if scaler_state is not None:
        current = child.grad_scaler.state_dict()
        child.grad_scaler.load_state_dict(
            {
                key: torch.full(
                    current[key].shape,
                    value,
                    dtype=current[key].dtype,
                    device=torch.device("cpu")
                    if current[key].device.type == "meta"
                    else current[key].device,
                )
                if isinstance(current[key], Tensor)
                else value
                for key, value in scaler_state.items()
            }
        )


def _discover_empty_child(child, declared, topology, count, modes):
    if declared is not None:
        modes.add(declared)
    if declared or hasattr(child, "distributed_optimizer_instance_id"):
        instances = _child_instances(child, topology)
        if count is not None and instances != count:
            raise ValueError("Megatron optimizer children disagree on instance counts")
        return instances
    return count


def _discover_child_class(inner, te):
    if not te:
        return type(inner).__name__
    adam_w_mode = getattr(inner, "adam_w_mode", 1)
    if adam_w_mode not in (0, 1):
        raise NotImplementedError("invalid TE FusedAdam adam_w_mode")
    return "TEFusedAdamW" if adam_w_mode else "TEFusedAdam"


def _discover_active_child(
    index,
    child,
    inner,
    kind,
    declared,
    topology,
    count,
    modes,
    transports,
    names,
    seen,
    local,
    loading,
    external,
):
    distributed = kind == "distributed"
    if declared is not None and declared != distributed:
        raise ValueError("Megatron optimizer wrapper disagrees with its configuration")
    modes.add(distributed)
    config = getattr(child, "config", None)
    te = _is_te_fused_adam(inner)
    encoding = _te_encoding(inner, config, kind) if te else None
    clocks = (
        [
            (bool(group["params"]), _te_group_clock(group.get("step")))
            for group in inner.param_groups
        ]
        if te and not loading
        else None
    )
    group_settings = _group_settings(inner, te=te)
    if distributed:
        instances = _child_instances(child, topology)
        if count is not None and instances != count:
            raise ValueError("Megatron optimizer children disagree on instance counts")
        count = instances
        domain, transport = _child_transport(child, topology, group_settings, instances)
        if transports.setdefault(domain, transport) != transport:
            raise ValueError(
                f"Megatron {domain} optimizer children disagree on exchange process group"
            )
        _collect_child_shards(
            index,
            child,
            inner,
            group_settings,
            names,
            seen,
            local,
            loading,
            external,
            domain,
            te,
        )
    else:
        entries = list(_replicated_parameters(child, inner, kind))
        domain = _child_domain(group_settings, (param for _, param, _ in entries))
        _collect_replicated_shards(
            index,
            entries,
            inner,
            group_settings,
            names,
            seen,
            local,
            loading,
            external,
            domain,
            te,
        )
    scaler = getattr(child, "grad_scaler", None)
    scaler_state = (
        None
        if scaler is None
        else _portable(
            scaler.state_dict(), "grad_scaler", allow_meta=loading and external
        )
    )
    return (
        count,
        domain,
        group_settings,
        scaler_state,
        _discover_child_class(inner, te),
        encoding,
        clocks,
    )


def _check_vocab_physical_coverage(name, physical, expected):
    physical.sort(key=lambda item: (item[1], item[2]))
    prev_end = 0
    for _, p_start, p_end in physical:
        if p_start >= p_end:
            continue
        if p_start != prev_end:
            raise ValueError(f"{name}: non-contiguous vocabulary optimizer coverage")
        prev_end = p_end
    if prev_end != expected:
        raise ValueError(f"{name}: incomplete vocabulary optimizer coverage")


def _scan_legacy_order(tensor_ids, fields, verify_key_fn):
    mutable_seen = False
    endpoints = set()
    for key in tensor_ids:
        field = fields[key]
        verifying = verify_key_fn(field)
        if verifying and mutable_seen:
            return True, endpoints
        mutable_seen |= not verifying
        if verifying and len(verifying) < len(field.owner_key):
            endpoints.update(set(field.owner_key) - set(verifying))
    return False, endpoints


def _endpoint_has_legacy_order(stage, ep, tensor_ids, fields, verify_key_fn):
    mutable_seen = False
    for key in tensor_ids:
        field = fields[key]
        owner = next(
            (
                owner
                for owner in field.owner_key
                if owner[0] == stage and (owner[1] == -1 or ep == -1 or owner[1] == ep)
            ),
            None,
        )
        if owner is None:
            continue
        verifies = owner in verify_key_fn(field)
        if verifies and mutable_seen:
            return True
        mutable_seen |= not verifies
    return False


def _validate_te_target_clocks(matched_groups, classes, distributed, chained):
    te_steps = set()
    for child_groups, cls in zip(matched_groups, classes, strict=True):
        if cls not in _TE_CLASSES:
            continue
        steps = {group["step"] for group in child_groups if group["params"]}
        if distributed and len(steps) > 1:
            raise ValueError("TE FusedAdam target child has inconsistent group clocks")
        te_steps.update(steps)
    if chained and len(te_steps) > 1:
        raise ValueError("TE FusedAdam target chain has inconsistent group clocks")


class OptimizerState:
    def __init__(
        self,
        optimizer,
        parameters,
        specs,
        owners,
        shape_hints: dict[str, str],
        topology,
        cells,
        ctx: RankContext,
        gather,
        loading: bool,
        data_accessor=None,
        *,
        expert_cells,
    ):
        self.parameters = parameters
        self.specs = specs
        self.owners = owners
        self.shape_hints = shape_hints
        self.topology = topology
        self.ctx = ctx
        self.gather = gather
        self.data_accessor = data_accessor
        self.slots: defaultdict[str, dict[str, Tensor]] = defaultdict(dict)
        self.saved_groups: list[list[dict[str, Any]]] = []
        self.saved_schema: dict[str, Any] = {}
        self.chained = hasattr(optimizer, "chained_optimizers")

        children, inners, self.local, self.transports, valid, report = (
            runtime._collective(
                ctx,
                lambda: self._discover(optimizer, loading),
                label="Megatron optimizer discovery",
            )
        )
        if data_accessor is not None:
            self._require_meta(valid)

        all_reports = gather(ctx, report)

        (
            self.dense_records,
            self.expert_records,
            self.domains,
            self.owner_aliases,
            self.canonical_check,
            self.groups,
            self.schema,
            self.distributed,
            self.instances,
            active_children,
            self.expected_digests,
        ) = runtime._collective(
            ctx,
            lambda: _agree_reports(
                all_reports,
                cells,
                expert_cells,
                loading,
                specs,
                owners,
                topology,
                data_accessor is not None,
            ),
            label="Megatron optimizer metadata agreement",
        )
        self.aliased_names = set().union(*self.owner_aliases.values())
        self.vocab_mode = any(
            spec.vocab_padded_rows is not None for spec in specs.values()
        )
        self.vocab_names = {
            name for name in self.domains if specs[name].vocab_padded_rows is not None
        }
        self.vocab_aliases = self.vocab_names & self.aliased_names
        self.model_staging = {}
        self.vocab_staging = {}
        self.vocab_records = runtime._collective(
            self.ctx,
            lambda: (
                {
                    coords: (
                        rank,
                        {
                            name: record
                            for name, record in all_reports[rank].shards.items()
                            if name in self.vocab_names
                        },
                    )
                    for coords, rank in cells.items()
                }
                if self.vocab_names and data_accessor is None
                else {}
            ),
            label="Megatron optimizer vocabulary records",
        )
        self.has_aliased = bool(self.aliased_names)
        self.children = [children[index] for index in active_children]
        self.inners = [inners[index] for index in active_children]
        self.local_scalers = [
            report.scalers[index] if inners[index] is not None else peer.scalers[index]
            for index, peer in active_children.items()
        ]
        indices = {index: position for position, index in enumerate(active_children)}
        for shard in self.local.values():
            shard.child = indices[shard.child]
        self.meshes = self._optimizer_meshes(cells, expert_cells)

    def _require_meta(self, valid):
        if self.ctx.coordinator is not None:
            valid = self.ctx.coordinator.vote(valid)
        if not valid:
            raise NotImplementedError(
                "data_accessor with a Megatron optimizer requires meta optimizer tensors"
            )

    @staticmethod
    def _is_meta_shard(inners, shard):
        if shard.master.device.type != "meta" or any(
            tensor.device.type != "meta" for tensor in shard.fields.values()
        ):
            return False
        existing = inners[shard.child].state.get(shard.master, {})
        return not any(
            isinstance(tensor, Tensor) and tensor.device.type != "meta"
            for key, tensor in existing.items()
            if key in _MOMENTS or key in ("max_exp_avg_sq", "master_param")
        )

    def _discover_one_child(
        self,
        index,
        child,
        topology,
        count,
        modes,
        transports,
        names,
        seen,
        local,
        loading,
        inners,
        groups,
        scalers,
        classes,
        encodings,
        group_clocks,
        child_domains,
    ):
        inner, kind = _inner_optimizer(child)
        inners.append(inner)
        declared = getattr(
            getattr(child, "config", None), "use_distributed_optimizer", None
        )
        if inner is None:
            count = _discover_empty_child(child, declared, topology, count, modes)
            groups.append(None)
            scalers.append(None)
            classes.append(None)
            encodings.append(None)
            group_clocks.append(None)
            child_domains.append(None)
            return count
        count, domain, group_settings, scaler_state, cls_name, encoding, clocks = (
            _discover_active_child(
                index,
                child,
                inner,
                kind,
                declared,
                topology,
                count,
                modes,
                transports,
                names,
                seen,
                local,
                loading,
                self.data_accessor is not None,
            )
        )
        child_domains.append(domain)
        groups.append(group_settings)
        scalers.append(scaler_state)
        classes.append(cls_name)
        encodings.append(encoding)
        group_clocks.append(clocks)
        return count

    def _discover(self, optimizer, loading):
        parameters, topology = self.parameters, self.topology
        if optimizer is None:
            raise NotImplementedError(
                "every Megatron PP stage requires a supported Megatron optimizer"
            )
        if any("LayerWise" in base.__name__ for base in type(optimizer).__mro__):
            raise NotImplementedError("Megatron layer-wise optimizer is not supported")
        children = list(getattr(optimizer, "chained_optimizers", (optimizer,)))
        names = {id(param): name for name, param in parameters.items()}
        inners, groups, scalers, classes = [], [], [], []
        encodings, group_clocks = [], []
        local: dict[str, LocalShard] = {}
        seen = {}
        transports, child_domains = {}, []
        modes = set()
        count = getattr(topology, "optimizer_instances", None)
        for index, child in enumerate(children):
            count = self._discover_one_child(
                index,
                child,
                topology,
                count,
                modes,
                transports,
                names,
                seen,
                local,
                loading,
                inners,
                groups,
                scalers,
                classes,
                encodings,
                group_clocks,
                child_domains,
            )
        if len(modes) > 1:
            raise ValueError(
                "cannot mix distributed and replicated Megatron optimizer children"
            )
        records = {
            name: ShardRecord(
                shard.child,
                shard.group,
                shard.start,
                shard.end,
                {key: tensor.dtype for key, tensor in shard.fields.items()},
                shard.step,
                shard.aliases_model,
                shard.master_role,
            )
            for name, shard in local.items()
        }
        transport_ids = {
            domain: (_group_name(group), device.type)
            for domain, (group, device) in transports.items()
        }
        return (
            children,
            inners,
            local,
            transports,
            self.data_accessor is None
            or all(self._is_meta_shard(inners, shard) for shard in local.values()),
            OptimizerReport(
                records,
                groups,
                scalers,
                classes,
                seen,
                transport_ids,
                child_domains,
                next(iter(modes), None),
                count,
                encodings,
                group_clocks,
                self.chained,
            ),
        )

    def _owner_mesh(self, domain, owners, cells, expert_cells):
        if domain == "expert":
            owner_cells = expert_cells
            stages = owners
            tp, dp = self.topology.etp_size, self.topology.edp_size
        else:
            owner_cells = cells
            stages = tuple(
                (owner if isinstance(owner, int) else owner[0],) for owner in owners
            )
            tp, dp = self.topology.tp_size, self.topology.dp_cp_size
        intra = dp // self.instances
        replicas = len(stages) * self.instances
        ranks = tuple(
            owner_cells[(*owner, t, k * intra + d)]
            for owner, k, t, d in product(
                stages, range(self.instances), range(tp), range(intra)
            )
        )
        shape = (replicas, tp, intra) if replicas > 1 else (tp, intra)
        return runtime._local_mesh(ranks, shape, self.ctx.world_size)

    def _optimizer_meshes(self, cells, expert_cells):
        return {
            (domain, owners): self._owner_mesh(domain, owners, cells, expert_cells)
            for domain, owners in {
                (domain, self.owners[name]) for name, domain in self.domains.items()
            }
        }

    def _field_order(self, info):
        phase = 2
        if info.field == _MASTER and self.specs[info.name].dtype == torch.float32:
            phase = int(info.name not in self.aliased_names)
        return (
            phase,
            info.domain,
            info.transport,
            info.owner_key,
            runtime._DTYPES[info.dtype],
            info.name,
            info.field,
        )

    def _fields(self, schema, *, loading):
        fields = {
            key: field
            for name, settings in schema["parameters"].items()
            for key, field in self._parameter_fields(
                name, settings["fields"], loading
            ).items()
        }
        return dict(
            sorted(fields.items(), key=lambda entry: self._field_order(entry[1]))
        )

    def _coordinates(self, domain):
        if domain == "expert":
            tp, dp, size = (
                self.topology.etp_rank,
                self.topology.edp_rank,
                self.topology.edp_size,
            )
        else:
            tp, dp, size = (
                self.topology.tp_rank,
                self.topology.dp_cp_rank,
                self.topology.dp_cp_size,
            )
        intra = size // self.instances
        return tp, dp % intra, intra

    def _owns(self, name):
        return any(
            owner == self.topology.pp_rank
            if isinstance(owner, int)
            else owner == (self.topology.pp_rank, self.topology.ep_rank)
            for owner in self.owners[name]
        )

    def _parameter_fields(self, name, fields, loading):
        domain = self.domains[name]
        tp_rank, rank, size = self._coordinates(domain)
        # Dense owners have no EP coordinate.
        owner_key = tuple(
            (owner, -1) if isinstance(owner, int) else owner
            for owner in self.owners[name]
        )
        shape = self.specs[name].local_shape
        numel = prod(shape)
        vocab = getattr(self.specs[name], "vocab_padded_rows", None) is not None
        alias_transferred = 0
        if vocab:
            rows, *tail = self.specs[name].shape
            tp_size = self.topology.tp_size
            width = prod(tail)
            dp_size, dp_rank = (size, rank) if self.distributed else (1, 0)
            start, end = _vocab_interval(
                rows, width, tp_size, tp_rank, dp_size, dp_rank
            )
            _, maximum = _vocab_interval(rows, width, tp_size, 0, dp_size, 0)
            local_size = end - start
            replicas = self.instances if self.distributed else self.topology.dp_cp_size
            transferred = rows * width * len(owner_key) * replicas
            alias_stages = (
                sum(name in self.owner_aliases[(stage,)] for stage, _ in owner_key)
                if loading
                else 0
            )
            alias_transferred = rows * width * alias_stages * replicas
        elif self.distributed:
            start, end = canonical_interval(shape, size, rank)
            _, maximum = canonical_interval(shape, size, 0)
            # Scalar saves broadcast once per intra-instance DP recipient.
            transferred = numel if shape else (1 if loading else size)
            local_size = end - start
        else:
            local_size = maximum = numel
            transferred = (
                numel
                if (
                    self.vocab_names
                    or (loading and self.vocab_mode and self.has_aliased)
                )
                else 0
            )
        return {
            f"state.{name}.{field}": OptimizerField(
                name,
                field,
                local_size if self._owns(name) else 0,
                maximum,
                transferred - (alias_transferred if field == _MASTER else 0),
                domain,
                owner_key,
                _FIELD_DTYPES[dtype],
                "vocab" if vocab else "dp",
            )
            for field, dtype in fields.items()
        }

    def _component(self, groups, schema, fields, *, loading):
        local_fields = {
            key: info for key, info in fields.items() if self._owns(info.name)
        }
        placeholders = {
            key: torch.empty(
                self._placeholder_shape(info),
                dtype=info.dtype,
                device="meta",
            )
            for key, info in fields.items()
        }

        def describe(key, _tensor, _ctx, _mesh):
            name = fields[key].name
            owners = self.owners[name]
            return self.specs[name].layout(
                owners,
                self.meshes[fields[key].domain, owners],
                optimizer=True,
                replica_count=len(owners) * self.instances,
                distributed=self.distributed,
                dtype=fields[key].dtype,
            )

        accessor = (
            StreamingMegatronOptimizerAccessor
            if self.distributed
            or self.vocab_names
            or (loading and self.vocab_mode and self.has_aliased)
            else ReplicatedMegatronOptimizerAccessor
        )
        result = runtime.build_component(
            "optimizer",
            placeholders,
            {"param_groups": groups, _SCHEMA: schema},
            self.ctx,
            describe=describe,
            data_accessor=self.data_accessor
            if self.data_accessor is not None
            else lambda request: accessor(
                self, local_fields, request, global_fields=fields
            ),
            loading=loading,
            global_inventory=True,
        )
        result.shape_hints = {
            key: self.shape_hints[info.name]
            for key, info in fields.items()
            if info.name in self.shape_hints
        }
        return result

    def _placeholder_shape(self, field):
        spec = self.specs[field.name]
        if field.transport == "vocab" and not self.distributed:
            start, end = _chunk(
                spec.shape[0], self.topology.tp_size, self.topology.tp_rank
            )
            return (end - start, *spec.shape[1:])
        if self.distributed and spec.local_shape:
            return (field.local_size,)
        return spec.local_shape

    def staged_model(self, name):
        return (self.vocab_staging if name in self.vocab_names else self.model_staging)[
            name
        ]

    def alias_model_offset(self, field):
        if not self.distributed:
            return 0
        tp_rank, dp_rank, dp_size = self._coordinates(field.domain)
        spec = self.specs[field.name]
        shape = spec.local_shape
        if field.transport == "vocab":
            rows, *tail = spec.shape
            start, end = _chunk(rows, self.topology.tp_size, tp_rank)
            shape = (end - start, *tail)
        start, _ = canonical_interval(shape, dp_size, dp_rank)
        return start

    def _vocab_replica_transfers(
        self, key, field, stage, replica, rows, width, padded, tp, intra, loading
    ):
        cells = [
            (t, d, *self.vocab_records[stage, t, replica * intra + d])
            for t, d in product(range(tp), range(intra))
        ]
        physical = [
            (
                rank,
                *_physical_vocab_interval(
                    rows, width, padded, t, record.start, record.end
                ),
            )
            for t, _, rank, records in cells
            if (record := records.get(field.name)) is not None
        ]
        canonical = [
            (rank, *_vocab_interval(rows, width, tp, t, intra, d))
            for t, d, rank, _ in cells
        ]
        expected = rows * width
        _check_vocab_physical_coverage(field.name, physical, expected)
        transfers = list(_vocab_transfers(key, physical, canonical, loading=loading))
        if sum(item.count for item in transfers) != expected:
            raise ValueError(
                f"{field.name}: vocabulary optimizer transfer count mismatch"
            )
        return transfers

    def _vocab_optimizer_transfers(self, key, field, loading):
        rows, *tail = self.specs[field.name].shape
        width = prod(tail)
        padded = self.specs[field.name].vocab_padded_rows
        assert padded is not None
        tp = self.topology.tp_size
        dp = self.topology.dp_cp_size
        intra = dp // self.instances if self.distributed else 1
        pairs = [
            (stage, replica)
            for stage, replica in product(self.owners[field.name], range(dp // intra))
            if not (
                loading
                and field.field == _MASTER
                and field.name in self.owner_aliases[(stage,)]
            )
        ]
        for stage, replica in pairs:
            yield from self._vocab_replica_transfers(
                key, field, stage, replica, rows, width, padded, tp, intra, loading
            )

    def is_alias(self, field: OptimizerField):
        owner = (
            ((self.topology.pp_rank, self.topology.ep_rank),)
            if field.domain == "expert"
            else (self.topology.pp_rank,)
        )
        return field.field == _MASTER and field.name in self.owner_aliases[owner]

    def verify_key(self, field: OptimizerField):
        if field.field != _MASTER:
            return ()
        return tuple(
            (stage, ep)
            for stage, ep in field.owner_key
            if field.name
            in self.owner_aliases[
                ((stage, ep),) if field.domain == "expert" else (stage,)
            ]
        )

    def legacy_order(self, tensor_ids, fields):
        interleaved, endpoints = _scan_legacy_order(tensor_ids, fields, self.verify_key)
        if interleaved:
            return True
        # A tied master may verify on only one endpoint. Its other endpoint
        # must spool the master if it will verify a later field.
        return any(
            _endpoint_has_legacy_order(stage, ep, tensor_ids, fields, self.verify_key)
            for stage, ep in endpoints
        )

    def transfers(self, key, field: OptimizerField, loading):
        if field.transport == "vocab":
            return self._vocab_optimizer_transfers(key, field, loading)
        if not self.distributed:
            return (Transfer(key, 0, 0, 0, 0, field.local_size),)
        _, _, size = self._coordinates(field.domain)
        records = (
            self.expert_records if field.domain == "expert" else self.dense_records
        )
        return _parameter_transfers(
            key, field.name, self.specs[field.name].local_shape, size, records, loading
        )

    def save_component(self) -> Component:
        return runtime._collective(
            self.ctx,
            lambda: self._component(
                self.groups,
                self.schema,
                self._fields(self.schema, loading=False),
                loading=False,
            ),
            label="Megatron optimizer save access preparation",
        )

    def _replica_coordinate(self, name):
        tp, dp, _ = self._coordinates(self.domains[name])
        return (
            0 if type(self.specs[name].tp) is Replicate else tp,
            dp if self.distributed else 0,
        )

    def _local_replica_report(self, replicated):
        return {
            (name, field, *self._replica_coordinate(name)): _shard_digest(tensor)
            for name, shard in self.local.items()
            if name in replicated and name not in self.canonical_check
            for field, tensor in shard.fields.items()
        }

    def _canonical_replica_report(self, accessor):
        # Agree on setup before any endpoint enters its transport group.
        stream = runtime._collective(
            self.ctx,
            lambda: accessor.replica_stream(self.canonical_check),
            label="Megatron optimizer canonical replica preparation",
        )
        runtime.core._admit_arm(self.ctx, stream)
        return runtime._collective(
            self.ctx,
            lambda: {
                (name, field, *self._replica_coordinate(name)): digest
                for (name, field), digest in stream.canonical_digests().items()
            },
            label="Megatron optimizer canonical replica digest",
        )

    def verify_replicas(self, accessor):
        if not self.expected_digests:
            return
        replicated = {name for name, *_ in self.expected_digests}
        local = runtime._collective(
            self.ctx,
            lambda: self._local_replica_report(replicated),
            label="Megatron optimizer replica digest",
        )
        if self.canonical_check:
            local.update(self._canonical_replica_report(accessor))
        _check_replica_digests(self.gather(self.ctx, local), self.expected_digests)

    def target(self, field: OptimizerField) -> Tensor:
        shard = self.local[field.name]
        if field.field == _MASTER and shard.master_role is None:
            return shard.master
        return self._moment(field.name, shard, field.field)

    def _moment(self, name, shard, field):
        slots = self.slots[name]
        if field not in slots:
            slots[field] = (
                self._new_moment(shard, field)
                if shard.master_role is None
                else self._te_slot(name, shard, field)
            )
        return slots[field]

    def _new_moment(self, shard, field):
        if self.data_accessor is not None:
            return torch.empty_like(shard.master)
        inner = self.inners[shard.child]
        existing = inner.state.get(shard.master, {})
        return _moment_slot(shard.master, existing.get(field))

    def _te_slot(self, name, shard, field):
        inner = self.inners[shard.child]
        main = shard.master
        dtype = _FIELD_DTYPES[self.saved_schema["parameters"][name]["fields"][field]]
        state_name = "master_param" if field == shard.master_role else field
        if self.data_accessor is not None:
            return torch.empty_like(main, dtype=dtype)
        live = inner.state.get(main, {})
        slot = live.get(state_name)
        if (
            isinstance(slot, Tensor)
            and slot.shape == main.shape
            and slot.dtype == dtype
            and slot.device == main.device
            and slot.is_contiguous()
            and not _shares_storage(slot, main)
            and not _shares_storage(slot, self.parameters[name])
        ):
            return slot
        initialize = getattr(inner, "_initialize_state", None)
        if not callable(initialize):
            return torch.empty_like(main, dtype=dtype)
        inner.state.setdefault(main, {})
        initialize(
            main,
            state_name,
            zero_buffer=False,
            store_param_remainders=field == _MASTER_REMAINDER,
        )
        slot = inner.state[main][state_name]
        _validate_field_tensors(
            name,
            {field: slot},
            tuple(main.shape),
            False,
            dtypes={field: dtype},
            device=main.device,
        )
        if _shares_storage(slot, main) or _shares_storage(slot, self.parameters[name]):
            raise ValueError(
                f"{name}.{field}: TE FusedAdam state must use separate storage"
            )
        return slot

    def prepare_load(
        self,
        state: CheckpointState,
        groups,
        field_keys,
        objects=None,
        tensor_schema=None,
    ) -> Component:
        schema = (objects or {}).get(_SCHEMA)
        if (
            (tensor_schema or {}).get("__native__")
            or not isinstance(schema, dict)
            or type(schema.get("version")) is not int
            or schema["version"] not in (1, 2)
        ):
            raise ValueError(
                "checkpoint lacks GDCP Megatron optimizer schema version 1 or 2"
            )
        if schema["version"] != self.schema["version"]:
            raise ValueError(
                "Megatron checkpoint has incompatible saved optimizer class or schema version"
            )
        parameters = schema.get("parameters")
        if (
            not isinstance(parameters, dict)
            or parameters.keys() != self.schema["parameters"].keys()
        ):
            raise ValueError("Megatron optimizer parameters differ from the checkpoint")
        live_scalers = [
            getattr(child, "grad_scaler", None) if inner is not None else None
            for child, inner in zip(self.children, self.inners, strict=True)
        ]
        matched_groups, matched_scalers, settings_by_name, child_by_name = (
            _match_saved_groups(
                groups,
                schema,
                self.groups,
                self.schema,
                self.local_scalers,
                live_scalers,
            )
        )
        _check_saved_fields(parameters, self.schema, settings_by_name, child_by_name)
        _validate_te_target_clocks(
            matched_groups, self.schema["classes"], self.distributed, self.chained
        )
        fields = self._fields(schema, loading=True)
        if field_keys != fields.keys() | {"param_groups", _SCHEMA}:
            raise ValueError(
                "Megatron optimizer tensor inventory differs from the checkpoint"
            )
        component = self._component(groups, schema, fields, loading=True)
        index = next(i for i, c in enumerate(state.components) if c.name == "optimizer")
        self.saved_groups = matched_groups
        self.saved_schema = {**schema, "grad_scalers": matched_scalers}
        state.components[index] = component
        return component

    @torch.no_grad()
    def restore(self):
        for name, shard in self.local.items():
            self._restore_shard(name, shard)
        active = [
            (child, groups, scaler_state, cls in _TE_CLASSES)
            for child, inner, groups, scaler_state, cls in zip(
                self.children,
                self.inners,
                self.saved_groups,
                self.saved_schema["grad_scalers"],
                self.schema["classes"],
                strict=True,
            )
            if inner is not None
        ]
        for child, groups, scaler_state, is_te in active:
            _restore_child(child, groups, scaler_state, te=is_te)

    def _zero_slot_padding(self, name, shard, slots):
        for slot in slots.values():
            self._zero_vocab_padding(name, shard, slot)

    def _restore_shard(self, name, shard):
        record = self.saved_schema["parameters"][name]
        inner = self.inners[shard.child]
        if self.schema["classes"][shard.child] in _TE_CLASSES:
            self._restore_te_shard(name, shard, inner, record["fields"])
            return
        if name in self.vocab_names and not shard.aliases_model:
            self._zero_vocab_padding(name, shard, shard.master)
        step = record["step"]
        if step is None:
            inner.state.pop(shard.master, None)
            return
        live = inner.state.get(shard.master, {})
        group = self.saved_groups[shard.child][shard.group]
        slots = {
            field: self._moment(name, shard, field)
            for field in record["fields"]
            if field != _MASTER
        }
        if name in self.vocab_names:
            self._zero_slot_padding(name, shard, slots)
        step_slot = _step_slot(shard.master, live.get("step"), group)
        step_slot.fill_(step)
        live.clear()
        live.update(slots, step=step_slot)
        inner.state[shard.master] = live

    def _zero_vocab_padding(self, name, shard, tensor):
        if self.data_accessor is not None:
            return
        rows, *tail = self.specs[name].shape
        width = prod(tail)
        padded = self.specs[name].vocab_padded_rows
        global_start = self.topology.tp_rank * padded * width + shard.start
        valid = max(0, min(rows * width - global_start, tensor.numel()))
        tensor.view(-1).narrow(0, valid, tensor.numel() - valid).zero_()

    def _restore_te_shard(self, name, shard, inner, fields):
        main = shard.master
        vocab = name in self.vocab_names
        if vocab and shard.master_role is None and not shard.aliases_model:
            self._zero_vocab_padding(name, shard, main)
        slots = self._collect_te_restore_slots(name, shard, fields, vocab)
        if not slots:
            inner.state.pop(main, None)
            getattr(inner, "_scales", {}).pop(main, None)
            return
        live = inner.state.setdefault(main, {})
        live.clear()
        live.update(slots)
        dtypes = getattr(inner, "name_to_dtype_map", {})
        scaled = {
            key: torch.ones([1], dtype=torch.float32, device=main.device)
            for key, slot in slots.items()
            if dtypes.get(key, slot.dtype) != torch.float32
            and slot.dtype != torch.int16
        }
        if scaled:
            scales = getattr(inner, "_scales", None)
            inner._scales = {} if scales is None else scales
            inner._scales[main] = scaled
        else:
            getattr(inner, "_scales", {}).pop(main, None)

    def _restore_one_te_slot(self, name, shard, field, vocab):
        key = "master_param" if field == shard.master_role else field
        slot = self._moment(name, shard, field)
        if vocab:
            self._zero_vocab_padding(name, shard, slot)
        return key, slot

    def _collect_te_restore_slots(self, name, shard, fields, vocab):
        return dict(
            self._restore_one_te_slot(name, shard, field, vocab)
            for field in fields
            if not (field == _MASTER and shard.master_role is None)
        )
