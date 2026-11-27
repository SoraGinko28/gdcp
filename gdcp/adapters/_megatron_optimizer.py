"""Canonical TP-local row ownership for Megatron's flat ZeRO-1 shards."""

import os
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
from itertools import chain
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
    Replicate,
)

from gdtensor_conn.coord import GlooCoordinator, NcclCoordinator

from ..access import DataAccessorRequest
from ..state import CheckpointState, Component, RankContext
from . import _torch_runtime as runtime


_SCHEMA = "_gdcp_megatron_optimizer"
_MASTER = "main_param"
_WINDOW_BUDGET = 256 * 1024 * 1024
_GROUP_OPTIONS = {
    "lr",
    "betas",
    "eps",
    "weight_decay",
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


def canonical_interval(shape, dp_size: int, dp_rank: int) -> tuple[int, int]:
    if not shape:
        return 0, 1
    rows, width = shape[0], prod(shape[1:])
    chunk = -(-rows // dp_size)
    return min(dp_rank * chunk, rows) * width, min((dp_rank + 1) * chunk, rows) * width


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


@dataclass(frozen=True)
class ShardRecord:
    child: int
    group: int
    start: int
    end: int
    fields: dict[str, torch.dtype]
    step: int | float | None
    aliases_model: bool


@dataclass(frozen=True)
class Transfer:
    key: str
    sender: int
    receiver: int
    input_offset: int
    output_offset: int
    count: int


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


def _inner_optimizer(child):
    if hasattr(child, "chained_optimizers"):
        raise NotImplementedError("nested Megatron ChainedOptimizer is not supported")
    if not all(hasattr(child, attr) for attr in _OPTIMIZER_ATTRS):
        raise NotImplementedError(
            "Megatron checkpointing requires DistributedOptimizer"
        )
    inner = child.optimizer
    if type(inner) not in (torch.optim.Adam, torch.optim.AdamW):
        raise NotImplementedError(
            "Megatron DistributedOptimizer requires PyTorch Adam or AdamW "
            "(TE/Apex FusedAdam is not supported)"
        )
    config = getattr(child, "config", None)
    if any(
        getattr(config, attr, False)
        for attr in (
            "use_precision_aware_optimizer",
            "use_precision_aware_optimizer_no_fp8_or_ds_fp8",
        )
    ):
        raise NotImplementedError("Megatron precision-aware optimizer is not supported")
    instances = getattr(
        getattr(child, "ddp_config", None),
        "num_distributed_optimizer_instances",
        1,
    )
    if instances > 1 or getattr(child, "distributed_optimizer_instance_id", 0) != 0:
        raise NotImplementedError(
            "multiple Megatron distributed optimizer instances are not supported"
        )
    return inner


def _child_transport(child, topology, settings):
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
    candidates = {
        domain
        for domain, expected in (
            ("dense", topology.dp_cp_members),
            ("expert", topology.edp_members),
        )
        if members == expected
    }
    declared = [
        options["is_expert_parallel"]
        for options in settings
        if "is_expert_parallel" in options
    ]
    if any(type(flag) is not bool for flag in declared):
        raise ValueError("Megatron optimizer is_expert_parallel must be a bool")
    domains = set(declared) | {
        not getattr(param, "allreduce", True)
        for param in child.model_param_gbuf_map
        if param.requires_grad
    }
    if len(domains) > 1:
        raise ValueError(
            "Megatron optimizer is_expert_parallel disagrees with parameter allreduce"
        )
    expert = next(iter(domains), candidates == {"expert"})
    domain = "expert" if expert else "dense"
    if domain not in candidates:
        raise ValueError(
            "Megatron optimizer data_parallel_group membership disagrees with "
            f"its {domain} domain (DP_CP or expert DP)"
        )
    return domain, _transport(group) if is_initialized() else (
        None,
        torch.device("cpu"),
    )


def _group_settings(inner):
    group_settings = []
    for group in inner.param_groups:
        unknown = group.keys() - _GROUP_OPTIONS - {"params", "param_names"}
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
                if key in _GROUP_OPTIONS
            }
        )
    return group_settings


def _local_shard(
    name, index, child, inner, param, entry, group_settings, loading, external
):
    span = entry["param"]
    start, end = int(span.start), int(span.end)
    if not 0 <= start <= end <= param.numel():
        raise ValueError(f"{name}: invalid Megatron optimizer shard interval")
    if start == end:
        return None
    group_index, param_index = child.model_param_group_index_map[param]
    main = inner.param_groups[group_index]["params"][param_index]
    fields = {_MASTER: main}
    step = None
    if not loading:
        raw = (
            child._get_main_param_and_optimizer_states(param)
            if inner.state.get(main)
            else {"param": main}
        )
        fields = {
            _MASTER if key == "param" else key: value
            for key, value in raw.items()
            if key != "step"
        }
        step = _portable(
            raw.get("step", inner.state.get(main, {}).get("step")), f"{name} step"
        )
        if step is not None and (type(step) not in (int, float) or step < 0):
            raise ValueError(f"{name}: invalid Megatron optimizer step")
        expected = _MOMENTS | (
            {"max_exp_avg_sq"} if group_settings[group_index].get("amsgrad") else set()
        )
        if fields.keys() != ({_MASTER} | expected if step is not None else {_MASTER}):
            raise ValueError(f"{name}: incomplete or unsupported Megatron Adam state")
    for key, tensor in fields.items():
        if (
            not isinstance(tensor, Tensor)
            or tensor.ndim != 1
            or tensor.numel() != end - start
            or tensor.dtype != main.dtype
            or tensor.dtype not in runtime._DTYPES
            or (not external and tensor.device.type == "meta")
        ):
            raise ValueError(f"{name}.{key}: invalid Megatron optimizer shard tensor")
    if main.dtype != torch.float32:
        raise NotImplementedError(f"{name}: Megatron optimizer master must be FP32")
    aliases = (
        param.device.type != "meta"
        and main.device.type != "meta"
        and main.untyped_storage().data_ptr() == param.untyped_storage().data_ptr()
    )
    if aliases and (
        param.dtype != main.dtype
        or not param.is_contiguous()
        or not main.is_contiguous()
        or main.storage_offset() != param.storage_offset() + start
    ):
        raise ValueError(f"{name}: FP32 master aliases the wrong model storage range")
    return LocalShard(index, group_index, start, end, main, aliases, fields, step)


def _collect_child_shards(
    index, child, inner, group_settings, names, seen, local, loading, external, domain
):
    for param, (
        buffer,
        dtype,
        bucket,
    ) in child.model_param_gbuf_map.items():
        if not param.requires_grad:
            continue
        name = names.get(id(param))
        if name is None:
            raise ValueError("Megatron optimizer parameter has no canonical model name")
        if name in seen:
            raise ValueError(
                f"{name}: Megatron chained optimizer parameter sets overlap"
            )
        seen[name] = domain
        entry = child.gbuf_ranges[buffer][dtype][bucket]["param_map"].get(param)
        if entry is None:
            continue
        shard = _local_shard(
            name, index, child, inner, param, entry, group_settings, loading, external
        )
        if shard is not None:
            local[name] = shard


def _shard_schema(name, shards, numel):
    first = shards[0]
    end = 0
    for shard in shards:
        if shard.start != end or shard.end <= shard.start:
            raise ValueError(
                f"{name}: Megatron optimizer shards overlap or leave a gap"
            )
        if (shard.child, shard.group, shard.fields, shard.step) != (
            first.child,
            first.group,
            first.fields,
            first.step,
        ):
            raise ValueError(f"{name}: Megatron optimizer fields or steps disagree")
        end = shard.end
    if end != numel:
        raise ValueError(
            f"{name}: Megatron optimizer shards do not cover the parameter"
        )
    return (first.child, first.group, first.fields, first.step)


def _row_schema(row, names, specs):
    schema = {}
    for name in specs:
        if name not in names:
            continue
        shards = sorted(
            (record[name] for record in row if name in record),
            key=lambda shard: shard.start,
        )
        if not shards:
            raise ValueError(
                f"{name}: Megatron optimizer parameter has no owning DP rank"
            )
        schema[name] = _shard_schema(name, shards, prod(specs[name].local_shape))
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


def _owner_optimizer_reports(peer_rows, specs, domain, replicated):
    reference = None
    rows = []
    replica_intervals = {}
    aliases = {}
    for peers in peer_rows:
        ids = [peer[5].get(domain) for peer in peers]
        if any(identity != ids[0] for identity in ids):
            raise ValueError(
                f"Megatron {domain} DP ranks disagree on the exchange process group"
            )
        names = {
            name for peer in peers for name, kind in peer[4].items() if kind == domain
        }
        row = [
            {
                name: record
                for name, record in peer[0].items()
                if peer[4][name] == domain
            }
            for peer in peers
        ]
        if set().union(*row) != names or not names <= specs.keys():
            raise ValueError(
                f"Megatron optimizer parameter has no owning {domain} DP rank"
            )
        _agree_shards(row, aliases, replica_intervals, replicated)
        schema = _row_schema(row, names, specs)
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
    else:
        field = sorted(
            key
            for key in first[2].keys() | other[2].keys()
            if first[2].get(key) != other[2].get(key)
        )[0]
    raise ValueError(f"Megatron optimizer replica differs for state.{name}.{field}")


def _agree_reports(
    all_reports, cells, expert_cells, loading, specs, owners, topology, external
):
    _, groups, scalers, classes, _, _, child_domains = all_reports[0]
    counts = [len(settings) for settings in groups]
    if any(
        other_classes != classes
        or other_domains != child_domains
        or [len(settings) for settings in other_groups] != counts
        or (not loading and other_scalers != scalers)
        for _, other_groups, other_scalers, other_classes, _, _, other_domains in all_reports
    ):
        raise ValueError(
            "Megatron optimizer groups, classes, domains or grad scalers disagree"
        )
    tied = {name for name, stages in owners.items() if len(stages) > 1}
    routed = {
        name for name, owned in owners.items() if owned and isinstance(owned[0], tuple)
    }
    replicated = (
        {name for name, spec in specs.items() if type(spec.tp) is Replicate}
        - tied
        - routed
        if not loading and not external and topology.tp_size > 1
        else set()
    )
    domains = defaultdict(set)
    for report in all_reports:
        for name, domain in report[4].items():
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

    stages = [
        _owner_optimizer_reports(
            (
                [all_reports[cells[stage, t, d]] for d in range(topology.dp_cp_size)]
                for t in range(topology.tp_size)
            ),
            dense_specs[stage],
            "dense",
            replicated,
        )
        for stage in range(topology.pp_size)
    ]
    experts = {
        (stage, ep): _owner_optimizer_reports(
            (
                [
                    all_reports[expert_cells[stage, ep, t, d]]
                    for d in range(topology.edp_size)
                ]
                for t in range(topology.etp_size)
            ),
            expert_specs[stage, ep],
            "expert",
            set(),
        )
        for stage in range(topology.pp_size)
        for ep in range(topology.ep_size)
    }

    canonical_check = set()
    if not loading and not external and topology.etp_size > 1:
        for (stage, ep), (schema, rows, _) in experts.items():
            canonical_check.update(
                name
                for name in schema
                if type(expert_specs[stage, ep][name].tp) is Replicate
                and len({_interval_signature(name, row) for row in rows}) > 1
            )
        for stage, (schema, rows, _) in enumerate(stages):
            canonical_check.update(
                name
                for name in schema
                if name in routed
                and type(dense_specs[stage][name].tp) is Replicate
                and len({_interval_signature(name, row) for row in rows}) > 1
            )
    for name in tied:
        first, *remaining = owners[name]
        for stage in remaining:
            _check_endpoint_schema(
                name, stages[first][0].get(name), stages[stage][0].get(name)
            )
        schema = stages[first][0].get(name)
        if schema is not None and not loading:
            child, group, *_ = schema
            settings = [
                all_reports[rank][1][child][group]
                for (stage, _, _), rank in cells.items()
                if stage in owners[name]
            ]
            if any(options != settings[0] for options in settings):
                raise ValueError(
                    f"Megatron optimizer replica differs for state.{name}.param_groups"
                )
        if not loading and not external:
            by_tp = defaultdict(set)
            for stage in owners[name]:
                for t, row in enumerate(stages[stage][1]):
                    where = t if type(specs[name].tp) is not Replicate else 0
                    by_tp[where].add(_interval_signature(name, row))
            if any(len(cuts) > 1 for cuts in by_tp.values()):
                canonical_check.add(name)
    if any(report[1] != groups for report in all_reports):
        raise ValueError("Megatron optimizer groups, classes or grad scalers disagree")
    reference = {
        name: record
        for schema, _, _ in chain(stages, experts.values())
        for name, record in schema.items()
    }
    memberships = defaultdict(list)
    field_schema = {}
    child_steps = {}
    for name, (child, group, fields, step) in reference.items():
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
    param_groups = [
        {**options, "params": memberships[child, group]}
        for child, child_groups in enumerate(groups)
        for group, options in enumerate(child_groups)
    ]
    return (
        stages[topology.pp_rank][1][topology.tp_rank],
        experts[topology.pp_rank, topology.ep_rank][1][topology.etp_rank],
        {name: domain for name, domain in sorted(domains.items())},
        {(stage,): aliases for stage, (_, _, aliases) in enumerate(stages)}
        | {((stage, ep),): aliases for (stage, ep), (_, _, aliases) in experts.items()},
        canonical_check,
        param_groups,
        {
            "version": 1,
            "classes": classes,
            "group_counts": counts,
            "grad_scalers": scalers,
            "parameters": field_schema,
        },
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


@dataclass(frozen=True)
class OptimizerField:
    name: str
    field: str
    local_size: int
    max_size: int
    transfer_size: int
    domain: str = "dense"
    owner_key: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Window:
    keys: tuple[str, ...]
    verifies: bool
    local_size: int
    rounds: int
    domain: str


def _window_plan(tensor_ids, fields, verifies, window_limit, round_limit):
    windows: list[Window] = []
    locations: dict[str, tuple[int, int]] = {}
    keys: list[str] = []
    current = ((), "dense", ())
    maximum = local = transferred = 0
    mutable_seen = legacy_order = False

    def close_window():
        rounds = -(-transferred // round_limit)
        windows.append(Window(tuple(keys), bool(current[0]), local, rounds, current[1]))

    for key in tensor_ids:
        field = fields[key]
        verify = verifies(field)
        boundary = (verify, field.domain, field.owner_key)
        legacy_order |= bool(verify) and mutable_seen
        mutable_seen |= not verify
        if keys and (current != boundary or maximum + field.max_size > window_limit):
            close_window()
            keys, maximum, local, transferred = [], 0, 0, 0
        locations[key] = (len(windows), local)
        keys.append(key)
        current = boundary
        maximum += field.max_size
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
        self.world_coordinator = optimizer.ctx.coordinator
        self.window_limit = max(1, _WINDOW_BUDGET // torch.float32.itemsize)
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
            if window.keys[0] not in self.fields:
                continue
            local_size = 0
            verifies = self._verifies(self.fields[window.keys[0]])
            for key in window.keys:
                field = self.fields[key]
                assert verifies == self._verifies(field)
                self.locations[key] = (len(self.windows), local_size)
                local_size += field.local_size
            self.windows.append(
                Window(window.keys, verifies, local_size, window.rounds, window.domain)
            )

        self._world_verify_pending = self.loading and self.optimizer.has_aliased
        self._legacy_order = self._world_verify_pending and self.optimizer.legacy_order(
            tensor_ids, self.global_fields
        )
        events = [
            TransferEvent(window, self.transports[window.domain])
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
        return self.loading and self.optimizer.is_alias(field)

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
        if self._legacy is not None:
            legacy, self._legacy = self._legacy, None
            legacy.close()

    def _next_event(self):
        self.event_pos += 1
        self.round_pos = 0

    def _next_round(self, window):
        self.round_pos += 1
        if self.round_pos == window.rounds:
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
            self._vote_verification()
        if self._legacy is not None:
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
            self._stage_legacy(canonical)
            return
        self._exchange(window, canonical)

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
        return torch.empty(window.local_size, dtype=torch.float32, device="cpu")

    def _stage_legacy(self, canonical):
        if self._legacy is None:
            spool_dir = os.environ.get("GDCP_MEGATRON_SPOOL_DIR") or None
            self._legacy = TemporaryFile(buffering=0, dir=spool_dir)
        data = memoryview(canonical.numpy()).cast("B")
        offset = 0
        while offset < data.nbytes:
            written = self._legacy.write(data[offset:])
            if not written:
                raise OSError(
                    "incomplete write staging legacy Megatron optimizer window"
                )
            offset += written

    def _replay_legacy(self, legacy):
        legacy.seek(0)
        for window in (item for item in self.windows if not item.verifies):
            self._canonical = self._read_legacy_window(legacy, window)
            self._exchange(window, self._canonical)
            self._canonical = None

    def _read_legacy_window(self, legacy, window):
        canonical = self._window_buffer(window)
        data = memoryview(canonical.numpy()).cast("B")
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
        width = torch.float32.itemsize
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
            for item in self.optimizer.transfers(key, self.fields[key], self.loading)
        )
        return _batches(transfers, self.round_limit)

    @torch.no_grad()
    def _exchange(self, window, canonical):
        event = self.schedule[self.event_pos]
        assert isinstance(event, TransferEvent) and event.window is window
        transport = event.transport
        if self._staging_domain != window.domain:
            self._send = self._receive = None
            self._staging_domain = window.domain
        if window.rounds == 0:
            self._next_event()
            return
        if transport.size == 1:
            for batch in self._rounds(window):
                self._next_round(window)
                for item in batch:
                    self._unpack(item, self._input(item, canonical), canonical)
            return
        guard = (
            torch.cuda.device(transport.device)
            if transport.device.type == "cuda"
            else nullcontext()
        )
        with guard:
            self._exchange_peers(event, canonical)

    def _exchange_peers(self, event, canonical):
        rank, device = event.transport.rank, event.transport.device
        max_send = max_receive = 0
        for batch in self._rounds(event.window):
            max_send = max(
                max_send, sum(item.count for item in batch if item.sender == rank)
            )
            max_receive = max(
                max_receive, sum(item.count for item in batch if item.receiver == rank)
            )
        if self._send is None or self._send.numel() < max_send:
            self._send = None
            self._send = torch.empty(max_send, dtype=torch.float32, device=device)
        if self._receive is None or self._receive.numel() < max_receive:
            self._receive = None
            self._receive = torch.empty(max_receive, dtype=torch.float32, device=device)
        for batch in self._rounds(event.window):
            self._exchange_round(event, batch, canonical, self._send, self._receive)

    def _exchange_round(self, event, batch, canonical, send, receive):
        transport = event.transport
        sends, receives, send_sizes, receive_sizes = _round_peers(
            batch, transport.rank, transport.size
        )
        offset = 0
        for item in chain.from_iterable(sends):
            send.narrow(0, offset, item.count).copy_(self._input(item, canonical))
            offset += item.count
        payload = send.narrow(0, 0, offset)
        output = receive.narrow(0, 0, sum(receive_sizes))
        assert transport.coordinator is not None
        if not transport.coordinator.vote(True):
            # All peers saw the same failed vote and skip the rest of this event.
            self._next_event()
            self._aborted = True
            raise RuntimeError("another rank aborted Megatron optimizer streaming")
        all_to_all_single(
            output, payload, receive_sizes, send_sizes, group=transport.group
        )
        self._next_round(event.window)
        offset = 0
        for item in chain.from_iterable(receives):
            self._unpack(item, output.narrow(0, offset, item.count), canonical)
            offset += item.count

    def _input(self, item, canonical):
        if self.loading:
            _, start = self.locations[item.key]
            return canonical.narrow(0, start + item.input_offset, item.count)
        field = self.fields[item.key]
        tensor = self.optimizer.local[field.name].fields[field.field].detach()
        return tensor.narrow(0, item.input_offset, item.count)

    def _unpack(self, item, payload, canonical):
        if not self.loading:
            _, start = self.locations[item.key]
            canonical.narrow(0, start + item.output_offset, item.count).copy_(payload)
            return
        field = self.fields[item.key]
        if self.optimizer.is_alias(field):
            self._compare_master(field, item, payload)
            return
        target = self.optimizer.target(field)
        target.narrow(0, item.output_offset, item.count).copy_(payload)

    def _compare_master(self, field, item, payload):
        shard = self.optimizer.local[field.name]
        target = shard.master.narrow(0, item.output_offset, item.count)
        if self._mismatch is None and not torch.equal(
            payload.to(target.device).view(torch.int32), target.view(torch.int32)
        ):
            self._mismatch = ValueError(
                f"{field.name}: checkpoint FP32 model and optimizer main_param disagree"
            )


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


def _training_options(group):
    return {
        key: value
        for key, value in group.items()
        if key not in ("params", "is_expert_parallel")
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
        or any(name not in ("Adam", "AdamW") for name in classes)
        or not isinstance(scalers, list)
        or len(scalers) != len(counts)
        or any(
            scaler is not None and not isinstance(scaler, dict) for scaler in scalers
        )
    ):
        raise ValueError("invalid Megatron optimizer classes or grad_scalers")
    _portable(scalers)
    empty_sources = {
        position for position, group in sources.items() if not group["params"]
    }
    options = {
        position: _training_options(group) for position, group in sources.items()
    }
    matched_groups: list[list[dict[str, Any]]] = [[] for _ in target_counts]
    feeds = [set() for _ in target_counts]
    settings_by_name = {}
    for position, target in targets.items():
        child, group = position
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
                    and options[origin] == _training_options(target)
                }
                if len(upstream) != 1:
                    raise ValueError(
                        f"Megatron optimizer target child {child} group {group} has no unambiguous saved empty group"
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


def _check_saved_fields(parameters, targets, settings_by_name, child_by_name):
    child_steps = {}
    for name, record in parameters.items():
        if (
            not isinstance(record, dict)
            or "step" not in record
            or not isinstance(record.get("fields"), dict)
        ):
            raise ValueError(f"{name}: invalid saved Megatron optimizer fields")
        step, fields = record["step"], record["fields"]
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
    width = max(1, _WINDOW_BUDGET // tensor.element_size())
    for start in range(0, tensor.numel(), width):
        count = min(width, tensor.numel() - start)
        host = tensor.detach().narrow(0, start, count).to("cpu").contiguous()
        digest.update(host.numpy())
    return digest.digest()


def _check_replica_digests(reports):
    first = {}
    for key, digest in chain.from_iterable(peer.items() for peer in reports):
        if first.setdefault(key, digest) != digest:
            name, field, *_ = key
            raise ValueError(
                f"Megatron optimizer replica differs for state.{name}.{field}"
            )


def _restore_child(child, groups, scaler_state):
    for group, saved in zip(child.optimizer.param_groups, groups, strict=True):
        options = dict(saved)
        options.pop("params")
        options.pop("is_expert_parallel", None)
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
        meshes,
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
        self.meshes = meshes
        self.shape_hints = shape_hints
        self.topology = topology
        self.ctx = ctx
        self.gather = gather
        self.data_accessor = data_accessor
        self.slots: defaultdict[str, dict[str, Tensor]] = defaultdict(dict)
        self.saved_groups: list[list[dict[str, Any]]] = []
        self.saved_schema: dict[str, Any] = {}

        self.children, self.local, self.transports, valid, report = runtime._collective(
            ctx,
            lambda: self._discover(optimizer, loading),
            label="Megatron optimizer discovery",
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
        self.has_aliased = bool(self.aliased_names)
        self.local_scalers = report[2]

    def _require_meta(self, valid):
        if self.ctx.coordinator is not None:
            valid = self.ctx.coordinator.vote(valid)
        if not valid:
            raise NotImplementedError(
                "data_accessor with Megatron DistributedOptimizer requires meta optimizer tensors"
            )

    @staticmethod
    def _is_meta_shard(children, shard):
        if shard.master.device.type != "meta" or any(
            tensor.device.type != "meta" for tensor in shard.fields.values()
        ):
            return False
        existing = children[shard.child].optimizer.state.get(shard.master, {})
        return not any(
            isinstance(tensor, Tensor) and tensor.device.type != "meta"
            for key, tensor in existing.items()
            if key in _MOMENTS or key == "max_exp_avg_sq"
        )

    def _discover(self, optimizer, loading):
        parameters, topology = self.parameters, self.topology
        if optimizer is None:
            raise NotImplementedError(
                "every Megatron PP stage requires a DistributedOptimizer"
            )
        children = list(getattr(optimizer, "chained_optimizers", (optimizer,)))
        if not children:
            raise NotImplementedError("empty Megatron ChainedOptimizer")
        names = {id(param): name for name, param in parameters.items()}
        groups, scalers, classes = [], [], []
        local: dict[str, LocalShard] = {}
        seen = {}
        transports, child_domains = {}, []
        for index, child in enumerate(children):
            inner = _inner_optimizer(child)
            group_settings = _group_settings(inner)
            domain, transport = _child_transport(child, topology, group_settings)
            if transports.setdefault(domain, transport) != transport:
                raise ValueError(
                    f"Megatron {domain} optimizer children disagree on exchange process group"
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
            classes.append(type(inner).__name__)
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
            )
            for name, shard in local.items()
        }
        transport_ids = {
            domain: (getattr(group, "group_name", None), device.type)
            for domain, (group, device) in transports.items()
        }
        return (
            children,
            local,
            transports,
            self.data_accessor is None
            or all(self._is_meta_shard(children, shard) for shard in local.values()),
            (records, groups, scalers, classes, seen, transport_ids, child_domains),
        )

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
            return phase, info.domain, info.owner_key, info.name, info.field

        return dict(sorted(fields.items(), key=lambda entry: order(entry[1])))

    def _coordinates(self, domain):
        if domain == "expert":
            return (
                self.topology.etp_rank,
                self.topology.edp_rank,
                self.topology.edp_size,
            )
        return self.topology.tp_rank, self.topology.dp_cp_rank, self.topology.dp_cp_size

    def _owns(self, name):
        return any(
            owner == self.topology.pp_rank
            if isinstance(owner, int)
            else owner == (self.topology.pp_rank, self.topology.ep_rank)
            for owner in self.owners[name]
        )

    def _parameter_fields(self, name, fields, loading):
        domain = self.domains[name]
        _, rank, size = self._coordinates(domain)
        # Dense owners have no EP coordinate.
        owner_key = tuple(
            (owner, -1) if isinstance(owner, int) else owner
            for owner in self.owners[name]
        )
        shape = self.specs[name].local_shape
        start, end = canonical_interval(shape, size, rank)
        _, maximum = canonical_interval(shape, size, 0)
        # Scalar saves broadcast once per DP recipient.
        transferred = prod(shape) if shape else (1 if loading else size)
        return {
            f"state.{name}.{field}": OptimizerField(
                name,
                field,
                end - start if self._owns(name) else 0,
                maximum,
                transferred,
                domain,
                owner_key,
            )
            for field in fields
        }

    def _component(self, groups, schema, fields, *, loading):
        local_fields = {
            key: info for key, info in fields.items() if self._owns(info.name)
        }
        placeholders = {
            key: torch.empty(
                () if not self.specs[info.name].local_shape else (info.local_size,),
                dtype=torch.float32,
                device="meta",
            )
            for key, info in fields.items()
        }

        def describe(key, _tensor, _ctx, _mesh):
            name = fields[key].name
            owners = self.owners[name]
            return self.specs[name].layout(owners, self.meshes[owners], optimizer=True)

        result = runtime.build_component(
            "optimizer",
            placeholders,
            {"param_groups": groups, _SCHEMA: schema},
            self.ctx,
            describe=describe,
            data_accessor=self.data_accessor
            if self.data_accessor is not None
            else lambda request: StreamingMegatronOptimizerAccessor(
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
        replicated = {
            name
            for name in self.schema["parameters"]
            if len(self.owners[name]) > 1
            or (
                (
                    self.topology.etp_size
                    if self.domains[name] == "expert"
                    else self.topology.tp_size
                )
                > 1
                and type(self.specs[name].tp) is Replicate
            )
        }
        if not replicated:
            return

        def coordinate(name):
            tp, dp, _ = self._coordinates(self.domains[name])
            return (0 if type(self.specs[name].tp) is Replicate else tp, dp)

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
        _check_replica_digests(self.gather(self.ctx, local))

    def target(self, field: OptimizerField) -> Tensor:
        shard = self.local[field.name]
        if field.field == _MASTER:
            return shard.master
        return self._moment(field.name, shard, field.field)

    def _moment(self, name, shard, field):
        slots = self.slots[name]
        if field not in slots:
            slots[field] = self._new_moment(shard, field)
        return slots[field]

    def _new_moment(self, shard, field):
        if self.data_accessor is not None:
            return torch.empty_like(shard.master)
        inner = self.children[shard.child].optimizer
        existing = inner.state.get(shard.master, {})
        return _moment_slot(shard.master, existing.get(field))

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
            or schema.get("version") != 1
        ):
            raise ValueError(
                "checkpoint lacks GDCP Megatron optimizer schema version 1"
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
        _check_saved_fields(
            parameters, self.schema["parameters"], settings_by_name, child_by_name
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
        for child, groups, scaler_state in zip(
            self.children,
            self.saved_groups,
            self.saved_schema["grad_scalers"],
            strict=True,
        ):
            _restore_child(child, groups, scaler_state)

    def _restore_shard(self, name, shard):
        record = self.saved_schema["parameters"][name]
        inner = self.children[shard.child].optimizer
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
        step_slot = _step_slot(shard.master, live.get("step"), group)
        step_slot.fill_(step)
        live.clear()
        live.update(slots, step=step_slot)
        inner.state[shard.master] = live
