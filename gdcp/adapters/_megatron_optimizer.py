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


def _transport(group, candidate, members):
    if (
        candidate is not None
        and get_backend(candidate) == "gloo"
        and tuple(get_process_group_ranks(candidate)) == members
    ):
        group = candidate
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


def _child_transport(child, topology, *, first):
    group = child.data_parallel_group
    if not is_initialized():
        if group is not None:
            raise ValueError(
                "Megatron optimizer DP group requires initialized torch.distributed"
            )
        return None
    members = tuple(
        get_process_group_ranks(group if group is not None else default_group.WORLD)
    )
    if members != topology.dp_cp_members:
        raise ValueError(
            "Megatron optimizer DP_CP groups must have the same membership and ordering"
        )
    if first:
        return _transport(
            group, getattr(child, "data_parallel_group_gloo", None), members
        )
    return None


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
    index, child, inner, group_settings, names, seen, local, loading, external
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
        seen.add(name)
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


def _stage_optimizer_reports(stage, all_reports, cells, topology, specs, replicated):
    reference = None
    rows = []
    replica_intervals = {}
    aliases = {}
    for t in range(topology.tp_size):
        peers = [all_reports[cells[stage, t, d]] for d in range(topology.dp_cp_size)]
        if any(peer[5] != peers[0][5] for peer in peers):
            raise ValueError(
                "Megatron DP_CP ranks disagree on the exchange process group"
            )
        row = [peer[0] for peer in peers]
        _agree_shards(row, aliases, replica_intervals, replicated)
        names = set().union(*(peer[4] for peer in peers))
        if set().union(*row) != names or not names <= specs.keys():
            raise ValueError("Megatron optimizer parameter has no owning DP_CP rank")
        schema = _row_schema(row, names, specs)
        if reference is not None and schema != reference:
            raise ValueError(
                "Megatron TP ranks disagree on the optimizer parameter/field schema"
            )
        reference = schema
        rows.append(row)
    assert reference is not None
    return reference, rows, {name for name, alias in aliases.items() if alias}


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


def _agree_reports(all_reports, cells, loading, specs, owners, topology, external):
    _, groups, scalers, classes, _, _ = all_reports[0]
    counts = [len(settings) for settings in groups]
    if any(
        other_classes != classes
        or [len(settings) for settings in other_groups] != counts
        or (not loading and other_scalers != scalers)
        for _, other_groups, other_scalers, other_classes, _, _ in all_reports
    ):
        raise ValueError("Megatron optimizer groups, classes or grad scalers disagree")
    tied = {name for name, stages in owners.items() if len(stages) > 1}
    replicated = (
        {name for name, spec in specs.items() if type(spec.tp) is Replicate} - tied
        if not loading and not external and topology.tp_size > 1
        else set()
    )
    stage_specs = [{} for _ in range(topology.pp_size)]
    for name, spec in specs.items():
        for stage in owners[name]:
            stage_specs[stage][name] = spec
    stages = [
        _stage_optimizer_reports(
            stage, all_reports, cells, topology, local_specs, replicated
        )
        for stage, local_specs in enumerate(stage_specs)
    ]
    canonical_check = set()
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
                    by_tp[where].add(
                        tuple(
                            (shard.start, shard.end)
                            if (shard := records.get(name)) is not None
                            else None
                            for records in row
                        )
                    )
            if any(len(cuts) > 1 for cuts in by_tp.values()):
                canonical_check.add(name)
    if any(report[1] != groups for report in all_reports):
        raise ValueError("Megatron optimizer groups, classes or grad scalers disagree")
    reference = {
        name: record for schema, _, _ in stages for name, record in schema.items()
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
        [aliases for _, _, aliases in stages],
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


@dataclass(frozen=True)
class Window:
    keys: tuple[str, ...]
    verifies: bool
    local_size: int
    rounds: int


def _window_plan(tensor_ids, fields, verifies, window_limit, round_limit):
    windows: list[Window] = []
    locations: dict[str, tuple[int, int]] = {}
    keys: list[str] = []
    verifying = False
    maximum = local = transferred = 0
    mutable_seen = legacy_order = False

    def close_window():
        rounds = -(-transferred // round_limit)
        windows.append(Window(tuple(keys), verifying, local, rounds))

    for key in tensor_ids:
        field = fields[key]
        verify = verifies(field)
        legacy_order |= verify and mutable_seen
        mutable_seen |= not verify
        if keys and (verifying != verify or maximum + field.max_size > window_limit):
            close_window()
            keys, maximum, local, transferred = [], 0, 0, 0
        locations[key] = (len(windows), local)
        keys.append(key)
        verifying = verify
        maximum += field.max_size
        local += field.local_size
        transferred += field.transfer_size
    if keys:
        close_window()
    return windows, locations, legacy_order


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
        self.group, self.device = optimizer.transport
        self.rank = optimizer.topology.dp_cp_rank
        self.size = optimizer.topology.dp_cp_size
        self.world_coordinator = optimizer.ctx.coordinator
        self.stage_coordinator = None
        if self.size > 1:
            if self.device.type == "cpu":
                self.stage_coordinator = GlooCoordinator(self.group)
            else:
                index = self.device.index
                self.stage_coordinator = NcclCoordinator(
                    torch.cuda.current_device() if index is None else index, self.group
                )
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
        self._total_rounds = 0
        self._stage_rounds_left = 0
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

        self._legacy_order = (
            self.loading
            and self.optimizer.has_aliased
            and self.optimizer.legacy_order(tensor_ids, self.global_fields)
        )
        self._prepare_windows([key for key in tensor_ids if key in self.fields])

    def _prepare_windows(self, keys):
        self.windows, self.locations, _ = _window_plan(
            keys, self.fields, self._verifies, self.window_limit, self.round_limit
        )
        self._total_rounds = (
            sum(window.rounds for window in self.windows) if self.size > 1 else 0
        )

    def replica_stream(self, names):
        fields = {key: info for key, info in self.fields.items() if info.name in names}
        stream = StreamingMegatronOptimizerAccessor(
            self.optimizer, fields, self.request
        )
        stream._gdcp_prepare_order(list(fields))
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
        self._world_verify_pending = self.loading and self.optimizer.has_aliased
        self._stage_rounds_left = self._total_rounds
        if self._world_verify_pending and self.size > 1:
            # Before verification, peers can only reach verification exchanges.
            # Mutable windows are either unopened or waiting in the legacy spool.
            self._stage_rounds_left = sum(
                window.rounds for window in self.windows if window.verifies
            )
        self._state = _StreamState.ARMED

    def _gdcp_disarm(self):
        if self._state is not _StreamState.ARMED:
            return
        self._state = _StreamState.UNARMED
        self._stage_rounds_left = 0
        self._world_verify_pending = False

    def _settle(self):
        self._state = _StreamState.SETTLED
        self._canonical = self._send = self._receive = None
        if self._legacy is not None:
            legacy, self._legacy = self._legacy, None
            legacy.close()

    def _gdcp_abort(self):
        if self._state is not _StreamState.ARMED:
            return
        stage_pending = self._stage_rounds_left > 0
        world_pending = self._world_verify_pending
        self._stage_rounds_left = 0
        self._world_verify_pending = False
        try:
            self._settle()
        finally:
            try:
                if stage_pending and self.stage_coordinator is not None:
                    self.stage_coordinator.vote(False)
            finally:
                if world_pending and self.optimizer.ctx.world_size > 1:
                    assert self.world_coordinator is not None
                    self.world_coordinator.vote(False)

    def _gdcp_drain(self):
        if self._state is not _StreamState.ARMED:
            return
        self._advance(len(self.windows))
        if self._world_verify_pending:
            self._vote_verification()
        if self._legacy is not None:
            self._replay_legacy(self._legacy)
        self._settle()

    def _gdcp_pause(self):
        """Keep the current window live across HF component switches."""

    def finish(self):
        self._gdcp_drain()

    def _gdcp_take_validation_error(self):
        error, self._validation_error = self._validation_error, None
        return error

    def _vote_verification(self):
        valid = self._mismatch is None
        if self.optimizer.ctx.world_size > 1:
            assert self.world_coordinator is not None
            valid = self.world_coordinator.vote(valid)
        self._world_verify_pending = False
        if not valid:
            error = self._mismatch or RuntimeError(
                "another rank failed during Megatron optimizer FP32 main_param validation"
            )
            self._validation_error = error
            self._stage_rounds_left = 0
            self._settle()
            raise error
        if self.size > 1:
            self._stage_rounds_left = sum(
                window.rounds for window in self.windows if not window.verifies
            )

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
        if self.size == 1:
            self._exchange_local(window, canonical)
            return
        guard = (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with guard:
            self._exchange_peers(window, canonical)

    def _exchange_local(self, window, canonical):
        for item in chain.from_iterable(self._rounds(window)):
            self._unpack(item, self._input(item, canonical), canonical)

    def _exchange_peers(self, window, canonical):
        max_send = max_receive = 0
        for batch in self._rounds(window):
            max_send = max(
                max_send, sum(item.count for item in batch if item.sender == self.rank)
            )
            max_receive = max(
                max_receive,
                sum(item.count for item in batch if item.receiver == self.rank),
            )
        if self._send is None or self._send.numel() < max_send:
            self._send = torch.empty(max_send, dtype=torch.float32, device=self.device)
        if self._receive is None or self._receive.numel() < max_receive:
            self._receive = torch.empty(
                max_receive, dtype=torch.float32, device=self.device
            )
        for batch in self._rounds(window):
            self._exchange_round(batch, canonical, self._send, self._receive)

    def _exchange_round(self, batch, canonical, send, receive):
        sends, receives, send_sizes, receive_sizes = _round_peers(
            batch, self.rank, self.size
        )
        offset = 0
        for item in chain.from_iterable(sends):
            send.narrow(0, offset, item.count).copy_(self._input(item, canonical))
            offset += item.count
        payload = send.narrow(0, 0, offset)
        output = receive.narrow(0, 0, sum(receive_sizes))
        assert self.stage_coordinator is not None
        # Packing and allocation precede the health vote on the transport group.
        if not self.stage_coordinator.vote(True):
            self._stage_rounds_left = 0
            raise RuntimeError("another rank aborted Megatron optimizer streaming")
        all_to_all_single(output, payload, receive_sizes, send_sizes, group=self.group)
        # Save can still serve ranges from its final window. Counting down
        # here lets a later I/O error skip the health vote once no rounds remain.
        self._stage_rounds_left -= 1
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


def _by_membership(child_groups):
    indexed = {}
    order = []
    seen = set()
    for group in child_groups:
        if (
            not isinstance(group, dict)
            or not isinstance(names := group.get("params"), list)
            or any(not isinstance(name, str) for name in names)
            or group.keys() - _GROUP_OPTIONS - {"params"}
        ):
            raise ValueError("invalid Megatron optimizer param_groups")
        members = frozenset(names)
        if (
            (members in indexed and (members or group != indexed[members]))
            or len(members) != len(names)
            or seen & members
        ):
            raise ValueError(
                "Megatron optimizer param_groups matching is ambiguous: duplicate membership"
            )
        _portable(group)
        indexed[members] = group
        order.append(members)
        seen.update(members)
    return indexed, order


def _match_saved_groups(groups, target_groups, group_counts):
    settings_by_name = {}
    child_by_name = {}
    matched_groups = []
    offset = 0
    for child, count in enumerate(group_counts):
        end = offset + count
        saved, _ = _by_membership(groups[offset:end])
        target, target_order = _by_membership(target_groups[offset:end])
        if saved.keys() != target.keys():
            raise ValueError("Megatron optimizer param_groups membership differs")
        matched_groups.append([saved[members] for members in target_order])
        for members, settings in saved.items():
            settings_by_name.update(dict.fromkeys(members, settings))
            child_by_name.update(dict.fromkeys(members, child))
        offset = end
    return matched_groups, settings_by_name, child_by_name


def _check_saved_fields(parameters, targets, settings_by_name, child_by_name):
    child_steps = {}
    for name, record in parameters.items():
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

        self.children, self.local, self.transport, valid, report = runtime._collective(
            ctx,
            lambda: self._discover(optimizer, loading),
            label="Megatron optimizer discovery",
        )
        if data_accessor is not None:
            self._require_meta(valid)

        all_reports = gather(ctx, report)

        (
            self.records,
            self.stage_aliases,
            self.canonical_check,
            self.groups,
            self.schema,
        ) = runtime._collective(
            ctx,
            lambda: _agree_reports(
                all_reports,
                cells,
                loading,
                specs,
                owners,
                topology,
                data_accessor is not None,
            ),
            label="Megatron optimizer metadata agreement",
        )
        self.aliased_names = set().union(*self.stage_aliases)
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
        seen = set()
        transport = (None, torch.device("cpu"))
        for index, child in enumerate(children):
            inner = _inner_optimizer(child)
            transport = _child_transport(child, topology, first=index == 0) or transport
            group_settings = _group_settings(inner)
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
        transport_id = (
            getattr(transport[0], "group_name", None),
            transport[1].type,
        )
        return (
            children,
            local,
            transport,
            self.data_accessor is None
            or all(self._is_meta_shard(children, shard) for shard in local.values()),
            (records, groups, scalers, classes, seen, transport_id),
        )

    def _fields(self, schema, *, loading):
        fields: dict[str, OptimizerField] = {}
        for name, settings in schema["parameters"].items():
            fields.update(self._parameter_fields(name, settings["fields"], loading))
        fp32_masters = sorted(
            (info.name not in self.aliased_names, info.name, key)
            for key, info in fields.items()
            if info.field == _MASTER and self.specs[info.name].dtype == torch.float32
        )
        return {**{key: fields[key] for _, _, key in fp32_masters}, **fields}

    def _parameter_fields(self, name, fields, loading):
        size, rank = self.topology.dp_cp_size, self.topology.dp_cp_rank
        shape = self.specs[name].local_shape
        start, end = canonical_interval(shape, size, rank)
        _, maximum = canonical_interval(shape, size, 0)
        # Intersections cover each TP-local element once. Scalar saves
        # broadcast instead, with one transfer per DP recipient.
        transferred = prod(shape) if shape else (1 if loading else size)
        return {
            f"state.{name}.{field}": OptimizerField(
                name, field, end - start, maximum, transferred
            )
            for field in fields
        }

    def _component(self, groups, schema, fields, *, loading):
        placeholders = {
            key: torch.empty(
                (info.local_size,) if self.specs[info.name].local_shape else (),
                dtype=torch.float32,
                device="meta",
            )
            for key, info in fields.items()
        }

        def describe(key, _tensor, _ctx, _mesh):
            name = fields[key].name
            stages = self.owners[name]
            return self.specs[name].layout(stages, self.meshes[stages], optimizer=True)

        local_fields = {
            key: info
            for key, info in fields.items()
            if self.topology.pp_rank in self.owners[info.name]
        }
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
        return self.is_stage_alias(field, self.topology.pp_rank)

    def is_stage_alias(self, field: OptimizerField, stage):
        return field.field == _MASTER and field.name in self.stage_aliases[stage]

    def legacy_order(self, tensor_ids, fields):
        mutable_seen = False
        for key in tensor_ids:
            field = fields[key]
            alias = field.field == _MASTER and field.name in self.aliased_names
            if alias and mutable_seen:
                return True
            mutable_seen |= not alias
        # A tied master can alias model storage on only one endpoint.
        for stage, aliases in enumerate(self.stage_aliases):
            if not aliases:
                continue
            mutable_seen = False
            for key in tensor_ids:
                field = fields[key]
                if stage not in self.owners[field.name]:
                    continue
                alias = self.is_stage_alias(field, stage)
                if alias and mutable_seen:
                    return True
                mutable_seen |= not alias
        return False

    def transfers(self, key, field: OptimizerField, loading):
        return _parameter_transfers(
            key,
            field.name,
            self.specs[field.name].local_shape,
            self.topology.dp_cp_size,
            self.records,
            loading,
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
            or (self.topology.tp_size > 1 and type(self.specs[name].tp) is Replicate)
        }
        if not replicated:
            return

        def coordinate(name):
            return (
                0 if type(self.specs[name].tp) is Replicate else self.topology.tp_rank
            )

        def report():
            return {
                (
                    name,
                    field,
                    coordinate(name),
                    self.topology.dp_cp_rank,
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
                    (name, field, coordinate(name), self.topology.dp_cp_rank): digest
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
        if (schema.get("classes"), schema.get("group_counts")) != (
            self.schema["classes"],
            self.schema["group_counts"],
        ):
            raise ValueError(
                "Megatron optimizer chain structure differs from the checkpoint"
            )
        if not isinstance(groups, list) or len(groups) != len(self.groups):
            raise ValueError(
                "Megatron optimizer param_groups differ from the checkpoint"
            )

        matched_groups, settings_by_name, child_by_name = _match_saved_groups(
            groups, self.groups, self.schema["group_counts"]
        )
        parameters = schema.get("parameters")
        if (
            not isinstance(parameters, dict)
            or parameters.keys() != self.schema["parameters"].keys()
        ):
            raise ValueError("Megatron optimizer parameters differ from the checkpoint")
        _check_saved_fields(
            parameters, self.schema["parameters"], settings_by_name, child_by_name
        )
        scalers = schema.get("grad_scalers")
        current = self.local_scalers
        if (
            not isinstance(scalers, list)
            or len(scalers) != len(current)
            or any(
                (saved is None) != (target is None)
                or (
                    target is not None
                    and (not isinstance(saved, dict) or saved.keys() != target.keys())
                )
                for saved, target in zip(scalers, current, strict=True)
            )
        ):
            raise ValueError(
                "Megatron optimizer grad scaler structure differs from the checkpoint"
            )
        _portable(scalers)
        fields = self._fields(schema, loading=True)
        if field_keys != fields.keys() | {"param_groups", _SCHEMA}:
            raise ValueError(
                "Megatron optimizer tensor inventory differs from the checkpoint"
            )
        component = self._component(groups, schema, fields, loading=True)
        index = next(i for i, c in enumerate(state.components) if c.name == "optimizer")
        self.saved_groups, self.saved_schema = matched_groups, schema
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
