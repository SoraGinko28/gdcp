"""Canonical Megatron Adam state for sharded and replicated optimizers."""

import os
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
from importlib import import_module
from itertools import chain, product
from math import isfinite, prod
from tempfile import TemporaryFile
from typing import Any, BinaryIO

import torch
from torch.distributed.distributed_c10d import (
    all_to_all_single,
    get_backend,
    get_process_group_ranks,
    group as default_group,
    is_initialized,
)
from torch import Tensor

from gdtensor.access import DTensorDataAccessor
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


_SCHEMA = "_gdcp_megatron_optimizer"
_MASTER = "main_param"
_MASTER_REMAINDER = "main_param_remainder"
_TE_CLASSES = {"TEFusedAdam", "TEFusedAdamW"}
_FIELD_DTYPES = {
    runtime._DTYPES[dtype]: dtype
    for dtype in (torch.float32, torch.bfloat16, torch.int16)
}
_WINDOW_BUDGET = 256 * 1024 * 1024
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
            if loading:
                sender, receiver, source, target = receiver, sender, target, source
            yield Transfer(key, sender, receiver, source, target, end - start)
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


def _transport(group):
    backends = get_backend(group).split(",")
    if "gloo" in backends or "cpu:gloo" in backends:
        return group, torch.device("cpu")
    if "nccl" in backends or "cuda:nccl" in backends:
        selected = default_group.WORLD if group is None else group
        bound = selected.bound_device_id if selected is not None else None
        return group, bound or torch.device("cuda", torch.cuda.current_device())
    raise NotImplementedError("Megatron optimizer exchange requires Gloo or NCCL")


def _is_te_fused_adam(inner):
    cls = type(inner)
    package = "transformer_engine.pytorch.optimizers"
    if cls.__name__ != "FusedAdam" or not (
        cls.__module__ == package or cls.__module__.startswith(package + ".")
    ):
        return False
    module = sys.modules.get(package)
    if module is None:
        try:
            module = import_module(package)
        except ModuleNotFoundError as exc:
            if exc.name in (
                "transformer_engine",
                "transformer_engine.pytorch",
                package,
            ):
                return False
            raise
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
    if not is_initialized():
        if group is not None:
            raise ValueError(
                "Megatron optimizer DP group requires initialized torch.distributed"
            )
        members = (topology.global_rank,)
    else:
        members = tuple(
            get_process_group_ranks(group if group is not None else default_group.WORLD)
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
    return domain, _transport(group) if is_initialized() else (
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
        model_by_master = {
            id(master): model for model, master in zip(models, masters, strict=True)
        }
        model_by_master.update((id(param), param) for param in aliases)
        for master in group["params"]:
            param = model_by_master.pop(id(master), None) if kind == "mixed" else master
            if param is None:
                if master.requires_grad:
                    raise ValueError(
                        "Megatron mixed-precision optimizer parameter is missing from wrapper maps"
                    )
                if inner.state.get(master):
                    raise ValueError(
                        "Megatron frozen or unmapped parameter has optimizer state"
                    )
                continue
            if not param.requires_grad:
                if inner.state.get(master):
                    raise ValueError(
                        "Megatron frozen or unmapped parameter has optimizer state"
                    )
                continue
            if getattr(param, "main_param_sharded", False):
                raise ValueError("Megatron replicated optimizer has a sharded master")
            yield index, param, master
        if model_by_master:
            raise ValueError(
                "Megatron mixed-precision masters are missing from their group"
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
        if distributed:
            schema[name] = _shard_schema(name, shards, numel)
        else:
            first = shards[0]
            metadata = _shard_metadata(first)
            if any(
                (shard.start, shard.end) != (0, numel)
                or _shard_metadata(shard) != metadata
                for shard in shards
            ):
                raise ValueError(f"{name}: Megatron optimizer replica metadata differs")
            schema[name] = metadata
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


def _agree_group_clocks(reports, active_children):
    clocks = {}
    active_clocks = {}
    synchronized = any(report.chained for report in reports)
    for child, peer in active_children.items():
        if peer.classes[child] not in _TE_CLASSES:
            continue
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
                clocks[child, group] = clock
                active_clocks[child, group] = clock
            else:
                clocks[child, group] = None
        if (
            peer.distributed
            and len({step for (c, _), step in active_clocks.items() if c == child}) > 1
        ):
            raise ValueError(
                f"TE FusedAdam child {child} has inconsistent group clocks"
            )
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


def _replica_expectations(layouts, specs, replicated, distributed):
    expected = Counter()
    canonical_check = set()
    for name in replicated:
        by_tp = defaultdict(list)
        for instances, rows in layouts[name]:
            for row_index, row in enumerate(rows):
                tp = 0 if type(specs[name].tp) is Replicate else row_index // instances
                by_tp[tp].append(row)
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
            for row in rows:
                record = next(records[name] for records in row if name in records)
                for dp, records in enumerate(row):
                    if canonical or name in records:
                        for field in record.fields:
                            expected[name, field, tp, dp if distributed else 0] += 1
    return canonical_check, expected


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
        spec = specs[name]
        for owner in owners[name]:
            if domain == "expert":
                if not isinstance(owner, tuple):
                    raise ValueError(
                        f"{name}: dense model parameter uses expert optimizer transport"
                    )
                expert_specs[owner][name] = spec
            else:
                stage = owner[0] if isinstance(owner, tuple) else owner
                if isinstance(owner, tuple) and (
                    topology.ep_size != 1 or topology.etp_size != topology.tp_size
                ):
                    raise ValueError(
                        f"{name}: routed expert requires expert optimizer transport"
                    )
                dense_specs[stage][name] = spec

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
            master = {"field": role, "dtype": "F32"}
            if role == _MASTER_REMAINDER:
                master.update(dtype="I16", model_dtype="BF16")
            field_schema[name]["master"] = master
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
    return (
        payload,
        output,
        output.view(payload.dtype),
        send_sizes,
        receive_sizes,
        receives,
    )


def _exchange_packed(transport, packed):
    payload, _, receive, send_sizes, receive_sizes, _ = packed
    all_to_all_single(
        receive, payload, receive_sizes, send_sizes, group=transport.group
    )


def _unpack_exchange(packed, consume):
    _, output, _, _, _, receives = packed
    offset = 0
    for item in chain.from_iterable(receives):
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


@dataclass(frozen=True)
class Transport:
    group: Any
    device: torch.device
    rank: int
    size: int
    coordinator: GlooCoordinator | NcclCoordinator | None

    @classmethod
    def build(cls, group, device, rank, size):
        coordinator = None
        if size > 1:
            if device.type == "cpu":
                coordinator = GlooCoordinator(group)
            else:
                index = device.index
                coordinator = NcclCoordinator(
                    torch.cuda.current_device() if index is None else index, group
                )
        return cls(group, device, rank, size, coordinator)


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


class StreamingMegatronOptimizerAccessor(DTensorDataAccessor):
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
        defer_all = self.loading and bool(
            getattr(optimizer, "vocab_mode", False)
            and getattr(optimizer, "has_aliased", False)
        )
        if (getattr(optimizer, "vocab_names", ()) or defer_all) and not getattr(
            optimizer, "distributed", True
        ):
            local = Transport(None, torch.device("cpu"), 0, 1, None)
            for field in self.global_fields.values():
                self.transports.setdefault(field.domain, local)
        self._alias_digests = []
        self._defer_verdict = defer_all
        self.world_coordinator = optimizer.ctx.coordinator
        self.window_limit = _WINDOW_BUDGET
        self.round_limit = self.window_limit
        self.windows: list[Window] = []
        self.locations: dict[str, tuple[int, int]] = {}
        self._state = _StreamState.UNARMED
        self._current = -1
        self._canonical: Tensor | None = None
        self._send: Tensor | None = None
        self._receive: Tensor | None = None
        self._legacy: BinaryIO | None = None
        self._legacy_order = False
        self.schedule: list[TransferEvent | WorldVerifyEvent] = []
        self.event_pos = self.round_pos = 0
        self._aborted = False
        self._staging_domain = None
        self._world_verify_pending = False
        self._mismatch: ValueError | None = None
        self._validation_error: Exception | None = None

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
        for window in global_windows:
            owns = window.keys[0] in self.fields
            if not owns and window.transport != "vocab":
                continue
            local_size = 0
            verifies = owns and self._verifies(self.fields[window.keys[0]])
            for key in window.keys if owns else ():
                field = self.fields[key]
                assert verifies == self._verifies(field)
                self.locations[key] = (len(self.windows), local_size)
                local_size += field.local_size
            self.windows.append(
                Window(
                    window.keys,
                    verifies,
                    local_size,
                    window.rounds,
                    window.domain,
                    window.dtype,
                    window.transport,
                )
            )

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

    def canonical_digests(self):
        report = {}
        try:
            for index, window in enumerate(self.windows):
                self._advance(index)
                assert self._canonical is not None
                for key in window.keys:
                    if key not in self.fields:
                        continue
                    field = self.fields[key]
                    _, start = self.locations[key]
                    report[field.name, field.field] = _shard_digest(
                        self._canonical.narrow(0, start, field.local_size)
                    )
            self._gdcp_drain()
        except BaseException:
            self._gdcp_abort()
            raise
        return report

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
        self.event_pos = self.round_pos = 0
        self._state = _StreamState.ARMED

    def _gdcp_disarm(self):
        if self._state is _StreamState.ARMED:
            self._state = _StreamState.UNARMED

    def _settle(self):
        self._state = _StreamState.SETTLED
        self._canonical = self._send = self._receive = None
        self._alias_digests.clear()
        if self._legacy is not None:
            legacy, self._legacy = self._legacy, None
            legacy.close()

    def _next_event(self):
        self.event_pos += 1
        self.round_pos = 0

    def _next_round(self, window):
        self.round_pos += 1
        if self.round_pos == window.rounds + (window.transport == "vocab"):
            self._next_event()

    def _gdcp_abort(self):
        if self._state is not _StreamState.ARMED:
            return
        self._aborted = True
        try:
            while self.event_pos < len(self.schedule):
                event = self.schedule[self.event_pos]
                self._next_event()
                if isinstance(event, WorldVerifyEvent):
                    if self.optimizer.ctx.world_size > 1:
                        assert self.world_coordinator is not None
                        self.world_coordinator.vote(False)
                    break
                if event.window.rounds and event.transport.coordinator is not None:
                    # The next vote makes all peers skip the rest of this event.
                    event.transport.coordinator.vote(False)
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
            if self._defer_verdict:
                self._digest_alias_window(window, canonical)
            if window.rounds:
                self._stage_legacy(canonical)
            return
        self._exchange(window, canonical)

    def _digest_alias_window(self, window, canonical):
        for key in window.keys:
            field = self.fields.get(key)
            if field is None:
                continue
            if not self.optimizer.is_alias(field) or not field.local_size:
                continue
            _, start = self.locations[key]
            model_offset = self.optimizer.alias_model_offset(field)
            limit = max(1, self.round_limit // field.dtype.itemsize)
            for offset in range(0, field.local_size, limit):
                count = min(limit, field.local_size - offset)
                digest = _shard_digest(canonical.narrow(0, start + offset, count))
                self._alias_digests.append(
                    (field.name, model_offset + offset, count, digest)
                )

    def _verify_alias_digests(self):
        if self._mismatch is not None:
            return
        for name, offset, count, digest in self._alias_digests:
            model = self.optimizer.staged_model(name).view(-1).narrow(0, offset, count)
            if _shard_digest(model) != digest:
                self._master_mismatch(name)
                break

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
        return torch.empty(window.local_size, dtype=window.dtype, device="cpu")

    def _stage_legacy(self, canonical):
        if self._legacy is None:
            spool_dir = os.environ.get("GDCP_MEGATRON_SPOOL_DIR") or None
            self._legacy = TemporaryFile(buffering=0, dir=spool_dir)
        data = memoryview(canonical.view(torch.uint8).numpy())
        offset = 0
        while offset < data.nbytes:
            written = self._legacy.write(data[offset:])
            if not written:
                raise OSError(
                    "incomplete write staging legacy Megatron optimizer window"
                )
            offset += written

    def _replay_legacy(self, legacy):
        if legacy is not None:
            legacy.seek(0)
        for window in (item for item in self.windows if not item.verifies):
            if window.rounds:
                assert legacy is not None
                self._canonical = self._read_legacy_window(legacy, window)
            self._exchange(window, self._canonical)
            self._canonical = None

    def _read_legacy_window(self, legacy, window):
        canonical = self._window_buffer(window)
        data = memoryview(canonical.view(torch.uint8).numpy())
        offset = 0
        while offset < data.nbytes:
            read = legacy.readinto(data[offset:])
            if not read:
                raise OSError(
                    "incomplete read restoring legacy Megatron optimizer window"
                )
            offset += read
        return canonical

    def _buffer(self, rng):
        if self._aborted:
            raise RuntimeError("another rank aborted Megatron optimizer streaming")
        if self._state is not _StreamState.ARMED:
            raise RuntimeError("Megatron optimizer accessor is not armed")
        key = rng.global_tensor_id
        index, start = self.locations[key]
        if index < self._current:
            raise ValueError(f"{key}: optimizer window was already flushed")
        offset = self.request.local_offset(key, rng.global_tensor_offset, rng.size)
        width = self.fields[key].dtype.itemsize
        if offset < 0 or offset + rng.size > self.fields[key].local_size * width:
            raise ValueError(f"{key}: range is outside the canonical optimizer shard")
        self._advance(index)
        assert self._canonical is not None
        return self._canonical.view(torch.uint8).narrow(
            0, start * width + offset, rng.size
        )

    def read_to_buffer(self, global_range, read_to_buffer):
        return self._access(global_range, read_to_buffer, loading=False)

    def write_from_buffer(self, global_range, write_from_buffer):
        return self._access(global_range, write_from_buffer, loading=True)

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

    def _rounds(self, window):
        transfers = (
            item
            for key in window.keys
            for item in self.optimizer.transfers(
                key, self.global_fields[key], self.loading
            )
        )
        return _batches(transfers, max(1, self.round_limit // window.dtype.itemsize))

    @torch.no_grad()
    def _exchange(self, window, canonical):
        event = self.schedule[self.event_pos]
        assert isinstance(event, TransferEvent) and event.window is window
        transport = event.transport
        staging_domain = "vocab" if window.transport == "vocab" else window.domain
        if self._staging_domain != staging_domain or (
            self._send is not None and self._send.dtype != window.dtype
        ):
            self._send = self._receive = None
            self._staging_domain = staging_domain
        if window.rounds == 0:
            self._next_event()
            return
        if transport.size == 1:
            for batch in self._rounds(window):
                self._next_round(window)
                for item in batch:
                    self._unpack(item, self._input(item, canonical), canonical)
            self._finish_vocab_exchange(event)
            return
        guard = (
            torch.cuda.device(transport.device)
            if transport.device.type == "cuda"
            else nullcontext()
        )
        with guard:
            self._exchange_peers(event, canonical)
            self._finish_vocab_exchange(event)

    def _finish_vocab_exchange(self, event):
        if event.window.transport == "vocab":
            self._exchange_vote(event.transport)
            self._next_round(event.window)

    def _exchange_peers(self, event, canonical):
        rank, device = event.transport.rank, event.transport.device
        dtype = event.window.dtype
        max_send = max_receive = 0
        for batch in self._rounds(event.window):
            max_send = max(
                max_send, sum(item.count for item in batch if item.sender == rank)
            )
            max_receive = max(
                max_receive, sum(item.count for item in batch if item.receiver == rank)
            )
        if (
            self._send is None
            or self._send.numel() < max_send
            or self._send.dtype != dtype
            or self._send.device != device
        ):
            self._send = None
            self._send = torch.empty(max_send, dtype=dtype, device=device)
        if (
            self._receive is None
            or self._receive.numel() < max_receive
            or self._receive.dtype != dtype
            or self._receive.device != device
        ):
            self._receive = None
            self._receive = torch.empty(max_receive, dtype=dtype, device=device)
        for batch in self._rounds(event.window):
            self._exchange_round(event, batch, canonical, self._send, self._receive)

    def _exchange_round(self, event, batch, canonical, send, receive):
        transport = event.transport
        packed = _pack_exchange(
            transport, batch, lambda item: self._input(item, canonical), send, receive
        )
        self._exchange_vote(transport)
        _exchange_packed(transport, packed)
        self._next_round(event.window)
        _unpack_exchange(
            packed, lambda item, payload: self._unpack(item, payload, canonical)
        )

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
        if self.optimizer.is_alias(field):
            if not self._defer_verdict:
                self._compare_master(field, item, payload)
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


class ReplicatedMegatronOptimizerAccessor(DTensorDataAccessor):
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
            if self._verify_event is not None and self.optimizer.ctx.world_size > 1:
                assert self.world_coordinator is not None
                self.world_coordinator.vote(False)
        finally:
            self._verify_event = None
            self._settle()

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
        return tensor.detach().view(-1).view(torch.uint8)

    def _spool(self, key, offset, host):
        if self._legacy is None:
            spool_dir = os.environ.get("GDCP_MEGATRON_SPOOL_DIR") or None
            self._legacy = TemporaryFile(buffering=0, dir=spool_dir)
        data = memoryview(host.numpy())
        while data:
            written = self._legacy.write(data)
            if not written:
                raise OSError(
                    "incomplete write staging legacy Megatron optimizer range"
                )
            data = data[written:]
        self._staged.append((key, offset, host.numel()))

    def _replay(self, legacy):
        legacy.seek(0)
        for key, offset, size in self._staged:
            dst = self._bytes(self.fields[key]).narrow(0, offset, size)
            host = (
                dst
                if dst.device.type == "cpu"
                else torch.empty(size, dtype=torch.uint8, device="cpu")
            )
            data = memoryview(host.numpy())
            while data:
                count = legacy.readinto(data)
                if not count:
                    raise OSError(
                        "incomplete read restoring legacy Megatron optimizer range"
                    )
                data = data[count:]
            if host is not dst:
                dst.copy_(host)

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

    def read_to_buffer(self, global_range, read_to_buffer):
        return self._access(global_range, read_to_buffer, loading=False)

    def write_from_buffer(self, global_range, write_from_buffer):
        return self._access(global_range, write_from_buffer, loading=True)

    def _access(self, rng, callback, *, loading):
        try:
            if self._state is not _StreamState.ARMED or self.loading != loading:
                raise RuntimeError("invalid Megatron optimizer access mode")
            key = rng.global_tensor_id
            field = self.fields[key]
            offset = self.request.local_offset(key, rng.global_tensor_offset, rng.size)
            if (
                offset < 0
                or offset + rng.size > field.local_size * field.dtype.itemsize
            ):
                raise ValueError(
                    f"{key}: range is outside the replicated optimizer tensor"
                )

            alias = loading and self.optimizer.is_alias(field)
            staging = loading and not alias and self._verify_event is not None
            if staging and not self._legacy_order:
                self._verify()
                staging = False
            # A legacy mutable range must avoid even requesting a live slot.
            flat = None if staging else self._bytes(field)
            for start in range(0, rng.size, self._chunk_bytes):
                size = min(self._chunk_bytes, rng.size - start)
                pos = offset + start
                if staging:
                    host = torch.empty(size, dtype=torch.uint8, device="cpu")
                    result = callback(host.data_ptr(), size)
                    if type(result) is Err:
                        return result
                    self._spool(key, pos, host)
                    continue
                assert flat is not None
                data = flat.narrow(0, pos, size)
                if loading and (alias or data.device.type != "cpu"):
                    host = torch.empty(size, dtype=torch.uint8, device="cpu")
                else:
                    host = data.to("cpu")
                result = callback(host.data_ptr(), size)
                if type(result) is Err:
                    return result
                if alias:
                    self._compare(field, data, host)
                elif loading and data.device.type != "cpu":
                    data.copy_(host)
            return Ok(None)
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))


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
        for index, group in enumerate(groups[offset : offset + count]):
            if (
                not isinstance(group, dict)
                or not isinstance(names := group.get("params"), list)
                or any(not isinstance(name, str) for name in names)
                or group.keys() - _GROUP_OPTIONS - {"params"}
            ):
                raise ValueError("invalid Megatron optimizer param_groups")
            _portable(group)
            position = (child, index)
            by_index[position] = group
            for name in names:
                if name in by_name:
                    raise ValueError(
                        f"{name}: duplicate Megatron optimizer group membership"
                    )
                by_name[name] = position
        offset += count
    return by_name, by_index


def _training_options(group, *, te=False):
    return {
        key: value
        for key, value in group.items()
        if key not in ("params", "is_expert_parallel") and not (te and key == "step")
    }


def _match_saved_groups(groups, schema, target_groups, target_schema, local_scalers):
    counts, classes = schema.get("group_counts"), schema.get("classes")
    scalers = schema.get("grad_scalers")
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
    target_encodings = target_schema.get("encodings", [None] * len(target_classes))
    if not isinstance(encodings, list) or len(encodings) != len(classes):
        raise ValueError("invalid Megatron optimizer encodings")
    source_clocks = {}
    for position, source in sources.items():
        if classes[position[0]] in _TE_CLASSES:
            if "step" not in source or source.keys() - _TE_GROUP_OPTIONS - {"params"}:
                raise ValueError(
                    "invalid TE FusedAdam optimizer group options or clock"
                )
            step = _te_group_clock(source["step"])
            if step is not None and not source["params"]:
                raise ValueError(
                    "invalid TE FusedAdam optimizer clock for empty logical group"
                )
            source_clocks[position] = step
    for cls, encoding in zip(classes, encodings, strict=True):
        if cls in _TE_CLASSES:
            if (
                not isinstance(encoding, dict)
                or encoding.keys()
                != {
                    "master_weights",
                    "store_param_remainders",
                    "exp_avg_dtype",
                    "exp_avg_sq_dtype",
                }
                or type(encoding["master_weights"]) is not bool
                or type(encoding["store_param_remainders"]) is not bool
                or any(
                    encoding[field] not in ("F32", "BF16")
                    for field in ("exp_avg_dtype", "exp_avg_sq_dtype")
                )
            ):
                raise ValueError("invalid TE FusedAdam optimizer encoding")
        elif encoding is not None:
            raise ValueError("invalid PyTorch Adam optimizer encoding")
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
            if (
                position in empty_sources
                and counts == target_counts
                and classes == target_classes
            ):
                upstream = {position}
            else:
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
        if any(classes[origin[0]] != target_classes[child] for origin in upstream):
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible saved optimizer class"
            )
        if any(encodings[origin[0]] != target_encodings[child] for origin in upstream):
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible saved optimizer encoding"
            )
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
        matched = {**first, "params": members}
        if te:
            steps = {source_clocks[origin] for origin in upstream}
            if len(steps) != 1:
                raise ValueError(
                    f"TE FusedAdam target child {child} group {group} has conflicting saved group clocks"
                )
            matched["step"] = steps.pop()
        matched_groups[child].append(matched)
        settings_by_name.update(dict.fromkeys(members, matched))
        feeds[child].update(origin[0] for origin in upstream)

    matched_scalers = []
    for child, (origins, target_scaler) in enumerate(
        zip(feeds, local_scalers, strict=True)
    ):
        if not origins:
            if counts != target_counts or classes != target_classes:
                raise ValueError(
                    f"Megatron optimizer target child {child} has no saved groups"
                )
            origins = {child}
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
        if (saved is None) != (target_scaler is None) or (
            saved is not None and saved.keys() != target_scaler.keys()
        ):
            raise ValueError(
                f"Megatron optimizer target child {child} has incompatible grad scaler structure"
            )
        matched_scalers.append(saved)

    return (
        matched_groups,
        matched_scalers,
        settings_by_name,
        {name: position[0] for name, position in target_names.items()},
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
            encoding = target_schema["encodings"][child]
            role = target.get("master")
            moments = {key: encoding[f"{key}_dtype"] for key in _MOMENTS}
            if role is None:
                valid = fields == {_MASTER: "F32"} or fields == {
                    _MASTER: "F32",
                    **moments,
                }
            else:
                valid = not fields or fields == {
                    role["field"]: role["dtype"],
                    **moments,
                }
            if not valid or step is not None or record.get("master") != role:
                raise ValueError(
                    f"{name}: invalid saved TE FusedAdam optimizer fields or master encoding"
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
        digest.update(host.view(torch.uint8).numpy())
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


def _restore_child(child, groups, scaler_state, *, te=False):
    for group, saved in zip(child.optimizer.param_groups, groups, strict=True):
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
            inner, kind = _inner_optimizer(child)
            inners.append(inner)
            config = getattr(child, "config", None)
            declared = getattr(config, "use_distributed_optimizer", None)
            if inner is None:
                if declared is not None:
                    modes.add(declared)
                if declared or hasattr(child, "distributed_optimizer_instance_id"):
                    instances = _child_instances(child, topology)
                    if count is not None and instances != count:
                        raise ValueError(
                            "Megatron optimizer children disagree on instance counts"
                        )
                    count = instances
                groups.append(None)
                scalers.append(None)
                classes.append(None)
                encodings.append(None)
                group_clocks.append(None)
                child_domains.append(None)
                continue

            distributed = kind == "distributed"
            if declared is not None and declared != distributed:
                raise ValueError(
                    "Megatron optimizer wrapper disagrees with its configuration"
                )
            modes.add(distributed)
            te = _is_te_fused_adam(inner)
            encoding = _te_encoding(inner, config, kind) if te else None
            encodings.append(encoding)
            group_clocks.append(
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
                    raise ValueError(
                        "Megatron optimizer children disagree on instance counts"
                    )
                count = instances
                domain, transport = _child_transport(
                    child, topology, group_settings, instances
                )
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
                    self.data_accessor is not None,
                    domain,
                    te,
                )
            else:
                entries = list(_replicated_parameters(child, inner, kind))
                domain = _child_domain(
                    group_settings, (param for _, param, _ in entries)
                )
                _collect_replicated_shards(
                    index,
                    entries,
                    inner,
                    group_settings,
                    names,
                    seen,
                    local,
                    loading,
                    self.data_accessor is not None,
                    domain,
                    te,
                )
            child_domains.append(domain)
            groups.append(group_settings)
            scaler = getattr(child, "grad_scaler", None)
            scalers.append(
                None
                if scaler is None
                else _portable(
                    scaler.state_dict(),
                    "grad_scaler",
                    allow_meta=loading and self.data_accessor is not None,
                )
            )
            if te:
                adam_w_mode = getattr(inner, "adam_w_mode", 1)
                if adam_w_mode not in (0, 1):
                    raise NotImplementedError("invalid TE FusedAdam adam_w_mode")
                classes.append("TEFusedAdamW" if adam_w_mode else "TEFusedAdam")
            else:
                classes.append(type(inner).__name__)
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
            domain: (getattr(group, "group_name", None), device.type)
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

    def _optimizer_meshes(self, cells, expert_cells):
        meshes = {}
        for domain, owners in {
            (domain, self.owners[name]) for name, domain in self.domains.items()
        }:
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
            meshes[domain, owners] = runtime._local_mesh(
                ranks, shape, self.ctx.world_size
            )
        return meshes

    def _fields(self, schema, *, loading):
        fields = {
            key: field
            for name, settings in schema["parameters"].items()
            for key, field in self._parameter_fields(
                name, settings["fields"], loading
            ).items()
        }

        def order(info):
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

        return dict(sorted(fields.items(), key=lambda entry: order(entry[1])))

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

    def _vocab_optimizer_transfers(self, key, field, loading):
        rows, *tail = self.specs[field.name].shape
        width = prod(tail)
        padded = self.specs[field.name].vocab_padded_rows
        assert padded is not None
        tp = self.topology.tp_size
        dp = self.topology.dp_cp_size
        intra = dp // self.instances if self.distributed else 1
        for stage, replica in product(self.owners[field.name], range(dp // intra)):
            if (
                loading
                and field.field == _MASTER
                and field.name in self.owner_aliases[(stage,)]
            ):
                continue
            physical, canonical = [], []
            for t, d in product(range(tp), range(intra)):
                rank, records = self.vocab_records[stage, t, replica * intra + d]
                if (record := records.get(field.name)) is not None:
                    physical.append(
                        (
                            rank,
                            *_physical_vocab_interval(
                                rows, width, padded, t, record.start, record.end
                            ),
                        )
                    )
                canonical.append((rank, *_vocab_interval(rows, width, tp, t, intra, d)))
            physical.sort(key=lambda item: (item[1], item[2]))
            prev_end = 0
            for _, p_start, p_end in physical:
                if p_start < p_end:
                    if p_start != prev_end:
                        raise ValueError(
                            f"{field.name}: non-contiguous vocabulary optimizer coverage"
                        )
                    prev_end = p_end
            expected = rows * width
            if prev_end != expected:
                raise ValueError(
                    f"{field.name}: incomplete vocabulary optimizer coverage"
                )
            transfers = list(
                _vocab_transfers(key, physical, canonical, loading=loading)
            )
            if sum(item.count for item in transfers) != expected:
                raise ValueError(
                    f"{field.name}: vocabulary optimizer transfer count mismatch"
                )
            yield from transfers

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
        mutable_seen = False
        endpoints = set()
        for key in tensor_ids:
            field = fields[key]
            verifying = self.verify_key(field)
            if verifying and mutable_seen:
                return True
            mutable_seen |= not verifying
            if verifying and len(verifying) < len(field.owner_key):
                endpoints.update(set(field.owner_key) - set(verifying))

        # A tied master may verify on only one endpoint. Its other endpoint
        # must spool the master if it will verify a later field.
        for stage, ep in endpoints:
            mutable_seen = False
            for key in tensor_ids:
                field = fields[key]
                owner = next(
                    (
                        owner
                        for owner in field.owner_key
                        if owner[0] == stage
                        and (owner[1] == -1 or ep == -1 or owner[1] == ep)
                    ),
                    None,
                )
                if owner is None:
                    continue
                verifies = owner in self.verify_key(field)
                if verifies and mutable_seen:
                    return True
                mutable_seen |= not verifies
        return False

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

    def verify_replicas(self, accessor):
        if not self.expected_digests:
            return
        replicated = {name for name, *_ in self.expected_digests}

        def coordinate(name):
            tp, dp, _ = self._coordinates(self.domains[name])
            return (
                0 if type(self.specs[name].tp) is Replicate else tp,
                dp if self.distributed else 0,
            )

        def report():
            return {
                (
                    name,
                    field,
                    *coordinate(name),
                ): _shard_digest(tensor)
                for name, shard in self.local.items()
                if name in replicated and name not in self.canonical_check
                for field, tensor in shard.fields.items()
            }

        local = runtime._collective(
            self.ctx, report, label="Megatron optimizer replica digest"
        )
        if self.canonical_check:
            # Agree on setup before any endpoint enters its transport group.
            stream = runtime._collective(
                self.ctx,
                lambda: accessor.replica_stream(self.canonical_check),
                label="Megatron optimizer canonical replica preparation",
            )
            runtime.core._admit_arm(self.ctx, stream)

            def canonical_report():
                return {
                    (name, field, *coordinate(name)): digest
                    for (name, field), digest in stream.canonical_digests().items()
                }

            local.update(
                runtime._collective(
                    self.ctx,
                    canonical_report,
                    label="Megatron optimizer canonical replica digest",
                )
            )
        _check_replica_digests(self.gather(self.ctx, local), self.expected_digests)

    def target(self, field: OptimizerField) -> Tensor:
        shard = self.local[field.name]
        if field.field == _MASTER and shard.master_role is None:
            return shard.master
        return self._moment(field.name, shard, field.field)

    def _moment(self, name, shard, field):
        slots = self.slots[name]
        if field not in slots:
            if shard.master_role is None:
                slots[field] = self._new_moment(shard, field)
            else:
                slots[field] = self._te_slot(name, shard, field)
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
        if callable(initialize):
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
            if _shares_storage(slot, main) or _shares_storage(
                slot, self.parameters[name]
            ):
                raise ValueError(
                    f"{name}.{field}: TE FusedAdam state must use separate storage"
                )
            return slot
        return torch.empty_like(main, dtype=dtype)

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
        matched_groups, matched_scalers, settings_by_name, child_by_name = (
            _match_saved_groups(
                groups, schema, self.groups, self.schema, self.local_scalers
            )
        )
        _check_saved_fields(parameters, self.schema, settings_by_name, child_by_name)
        te_steps = set()
        for child_groups, cls in zip(
            matched_groups, self.schema["classes"], strict=True
        ):
            if cls in _TE_CLASSES:
                steps = {group["step"] for group in child_groups if group["params"]}
                if self.distributed and len(steps) > 1:
                    raise ValueError(
                        "TE FusedAdam target child has inconsistent group clocks"
                    )
                te_steps.update(steps)
        if self.chained and len(te_steps) > 1:
            raise ValueError("TE FusedAdam target chain has inconsistent group clocks")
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
        for child, inner, groups, scaler_state, cls in zip(
            self.children,
            self.inners,
            self.saved_groups,
            self.saved_schema["grad_scalers"],
            self.schema["classes"],
            strict=True,
        ):
            if inner is not None:
                _restore_child(child, groups, scaler_state, te=cls in _TE_CLASSES)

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
            for slot in slots.values():
                self._zero_vocab_padding(name, shard, slot)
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
        slots = {}
        for field in fields:
            if field == _MASTER and shard.master_role is None:
                continue
            key = "master_param" if field == shard.master_role else field
            slots[key] = self._moment(name, shard, field)
            if vocab:
                self._zero_vocab_padding(name, shard, slots[key])
        if not slots:
            inner.state.pop(main, None)
            if hasattr(inner, "_scales"):
                inner._scales.pop(main, None)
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
            if not hasattr(inner, "_scales"):
                inner._scales = {}
            inner._scales[main] = scaled
        elif hasattr(inner, "_scales"):
            inner._scales.pop(main, None)
