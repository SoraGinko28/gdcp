"""Canonical TP-local row ownership for Megatron's flat ZeRO-1 shards."""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import chain
from math import isfinite, prod
from typing import Any

import torch
from torch.distributed.distributed_c10d import (
    all_to_all_single,
    get_backend,
    get_process_group_ranks,
    group as default_group,
    is_initialized,
)
from torch import Tensor

from gdtensor.builder import GlobalTensorMeta, NaiveDTensor, Replicate, Shard

from ..state import CheckpointState, Component, RankContext
from . import _torch_runtime as runtime


_SCHEMA = "_gdcp_megatron_optimizer"
_MASTER = "main_param"
_BUDGET = 256 * 1024 * 1024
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


def _portable(value):
    if isinstance(value, Tensor) and value.numel() == 1:
        value = value.reshape(()).item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("non-finite float in Megatron optimizer state")
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_portable(item) for item in value)
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _portable(item) for key, item in value.items()}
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
        bound = group.bound_device_id if group is not None else None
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
    if members != topology.dp_members:
        raise ValueError(
            "Megatron optimizer DP groups must have the same membership and ordering"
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
                key: _portable(value)
                for key, value in group.items()
                if key in _GROUP_OPTIONS
            }
        )
    return group_settings


def _local_shard(name, index, child, inner, param, entry, group_settings, loading):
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
        step = _portable(raw.get("step", inner.state.get(main, {}).get("step")))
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
            or tensor.device.type == "meta"
        ):
            raise ValueError(f"{name}.{key}: invalid Megatron optimizer shard tensor")
    if main.dtype != torch.float32:
        raise NotImplementedError(f"{name}: Megatron optimizer master must be FP32")
    aliases = main.untyped_storage().data_ptr() == param.untyped_storage().data_ptr()
    if aliases and (
        param.dtype != main.dtype
        or not param.is_contiguous()
        or not main.is_contiguous()
        or main.storage_offset() != param.storage_offset() + start
    ):
        raise ValueError(f"{name}: FP32 master aliases the wrong model storage range")
    return LocalShard(index, group_index, start, end, main, aliases, fields, step)


def _collect_child_shards(
    index, child, inner, group_settings, names, seen, local, loading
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
            name, index, child, inner, param, entry, group_settings, loading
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


def _row_schema(row, names, parameters):
    schema = {}
    for name in parameters:
        if name not in names:
            continue
        shards = sorted(
            (record[name] for record in row if name in record),
            key=lambda shard: shard.start,
        )
        schema[name] = _shard_schema(name, shards, parameters[name].numel())
    return schema


def _agree_reports(report, all_reports, cells, loading, parameters, topology):
    _, groups, scalers, classes, _, _ = report
    for _, other_groups, other_scalers, other_classes, _, _ in all_reports:
        if (other_groups, other_classes) != (groups, classes) or (
            not loading and other_scalers != scalers
        ):
            raise ValueError(
                "Megatron optimizer groups, classes or grad scalers disagree"
            )
    reference = None
    row_records = []
    for t in range(topology.tp_size):
        peers = [all_reports[cells[t, d]] for d in range(topology.dp_size)]
        if any(peer[5] != peers[0][5] for peer in peers):
            raise ValueError("Megatron DP ranks disagree on the exchange process group")
        row = [peer[0] for peer in peers]
        names = set().union(*(peer[4] for peer in peers))
        if set().union(*row) != names:
            raise ValueError("Megatron optimizer parameter has no owning DP rank")
        schema = _row_schema(row, names, parameters)
        if reference is not None and schema != reference:
            raise ValueError(
                "Megatron TP ranks disagree on the optimizer parameter/field schema"
            )
        reference = schema
        if t == topology.tp_rank:
            row_records = row
    assert reference is not None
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
        row_records,
        param_groups,
        {
            "version": 1,
            "classes": classes,
            "group_counts": [len(settings) for settings in groups],
            "grad_scalers": scalers,
            "parameters": field_schema,
        },
    )


def _allocate_staging(parameters, schema, topology, staging):
    dtypes = {code: dtype for dtype, code in runtime._DTYPES.items()}
    names = {}
    for name, settings in schema["parameters"].items():
        shape = parameters[name].shape
        start, end = canonical_interval(shape, topology.dp_size, topology.dp_rank)
        for field, code in settings["fields"].items():
            key = f"state.{name}.{field}"
            staging[key] = torch.empty(end - start, dtype=dtypes[code], device="cpu")
            names[key] = name

    return names


def _parameter_transfers(name, fields, shape, size, records, loading):
    _, chunk = canonical_interval(shape, size, 0)
    for meg_rank, record in enumerate(records):
        shard = record.get(name)
        if shard is None:
            continue
        yield from _shard_transfers(
            name, fields, shape, size, chunk, meg_rank, shard, loading
        )


def _shard_transfers(name, fields, shape, size, chunk, meg_rank, shard, loading):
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
        for field, dtype in fields.items():
            key = f"state.{name}.{field}"
            yield dtype, Transfer(key, sender, receiver, source, target, end - start)


def _exchange_round_plan(batch, source, destination, rank, size):
    sends: list[list[Tensor]] = [[] for _ in range(size)]
    receives: list[list[Tensor]] = [[] for _ in range(size)]
    for item in batch:
        if item.sender == rank:
            sends[item.receiver].append(
                source[item.key].narrow(0, item.input_offset, item.count)
            )
        if item.receiver == rank:
            receives[item.sender].append(
                destination[item.key].narrow(0, item.output_offset, item.count)
            )
    send_sizes = [sum(t.numel() for t in peer) for peer in sends]
    receive_sizes = [sum(t.numel() for t in peer) for peer in receives]
    return sends, receives, send_sizes, receive_sizes


def _exchange_plans(transfers, source, destination, rank, size, device):
    grouped = defaultdict(list)
    for code, transfer in transfers:
        grouped[code].append(transfer)
    plans = []
    for dtype, code in runtime._DTYPES.items():
        if code not in grouped:
            continue
        budget = _BUDGET // dtype.itemsize
        rounds = [
            _exchange_round_plan(batch, source, destination, rank, size)
            for batch in _batches(grouped[code], budget)
        ]
        maximum_send = max((sum(sizes) for _, _, sizes, _ in rounds), default=0)
        maximum_receive = max((sum(sizes) for _, _, _, sizes in rounds), default=0)
        send = torch.empty(maximum_send, dtype=dtype, device=device)
        receive = torch.empty(maximum_receive, dtype=dtype, device=device)
        plans.append((rounds, send, receive))
    return plans


def _run_exchange(plans, group, size):
    for rounds, send, receive in plans:
        for sends, receives, send_sizes, receive_sizes in rounds:
            _run_exchange_round(
                send, receive, sends, receives, send_sizes, receive_sizes, group, size
            )


def _run_exchange_round(
    send, receive, sends, receives, send_sizes, receive_sizes, group, size
):
    offset = 0
    for tensor in chain.from_iterable(sends):
        send.narrow(0, offset, tensor.numel()).copy_(tensor)
        offset += tensor.numel()
    output = receive.narrow(0, 0, sum(receive_sizes))
    payload = send.narrow(0, 0, offset)
    if size == 1:
        output.copy_(payload)
    else:
        all_to_all_single(output, payload, receive_sizes, send_sizes, group=group)
    offset = 0
    for tensor in chain.from_iterable(receives):
        tensor.copy_(receive.narrow(0, offset, tensor.numel()))
        offset += tensor.numel()


def _by_membership(child_groups):
    indexed = {}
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
        if members in indexed or len(members) != len(names) or seen & members:
            raise ValueError(
                "Megatron optimizer param_groups matching is ambiguous: duplicate membership"
            )
        _portable(group)
        indexed[members] = group
        seen.update(members)
    return indexed


def _match_saved_groups(groups, target_groups, group_counts):
    settings_by_name = {}
    child_by_name = {}
    matched_groups = []
    offset = 0
    for child, count in enumerate(group_counts):
        end = offset + count
        saved = _by_membership(groups[offset:end])
        target = _by_membership(target_groups[offset:end])
        if saved.keys() != target.keys():
            raise ValueError("Megatron optimizer param_groups membership differs")
        matched_groups.append([saved[members] for members in target])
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


def _restore_slots(name, shard, record, existing, group, destination):
    slots = {}
    for field in record["fields"]:
        destination[f"state.{name}.{field}"] = torch.empty(
            shard.end - shard.start, dtype=shard.master.dtype, device="cpu"
        )
        if field != _MASTER:
            slots[field] = _moment_slot(shard.master, existing.get(field))
    if record["step"] is not None:
        slots["step"] = _step_slot(shard.master, existing.get("step"), group)
    return slots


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
        if group.get("capturable") or group.get("fused")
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


def _verify_aliases(shards, destination):
    for name, shard in shards.items():
        if not shard.aliases_model:
            continue
        saved = destination[f"state.{name}.{_MASTER}"].to(shard.master.device)
        # Compare the FP32 storage bytes, including signed zeros.
        if not torch.equal(saved.view(torch.int32), shard.master.view(torch.int32)):
            raise ValueError(
                f"{name}: checkpoint FP32 model and optimizer main_param disagree"
            )


def _restore_shard(name, shard, state, step, destination, inner_state):
    if not shard.aliases_model:
        shard.master.copy_(destination[f"state.{name}.{_MASTER}"])
    for field, tensor in state.items():
        if field == "step":
            tensor.fill_(step)
        else:
            tensor.copy_(destination[f"state.{name}.{field}"])
    if state:
        live = inner_state.setdefault(shard.master, {})
        live.clear()
        live.update(state)
    else:
        inner_state.pop(shard.master, None)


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
                key: current[key].new_full(current[key].shape, value)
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
        layouts,
        shape_hints: dict[str, str],
        topology,
        mesh,
        cells,
        ctx: RankContext,
        gather,
        loading: bool,
    ):
        self.parameters = parameters
        self.layouts = layouts
        self.shape_hints = shape_hints
        self.topology = topology
        self.mesh = mesh
        self.ctx = ctx
        self.staging: dict[str, Tensor] = {}
        self.saved_groups: list[list[dict[str, Any]]] = []
        self.saved_schema: dict[str, Any] = {}

        self.children, self.local, self.transport, report = runtime._collective(
            ctx,
            lambda: self._discover(optimizer, loading),
            label="Megatron optimizer discovery",
        )
        # Vote before gathering metadata and again before any DP payload exchange.
        all_reports = gather(ctx, report)

        self.records, self.groups, self.schema = runtime._collective(
            ctx,
            lambda: _agree_reports(
                report, all_reports, cells, loading, parameters, topology
            ),
            label="Megatron optimizer metadata agreement",
        )

    def _discover(self, optimizer, loading):
        parameters, topology = self.parameters, self.topology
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
            scalers.append(None if scaler is None else _portable(scaler.state_dict()))
            classes.append(type(inner).__name__)
            _collect_child_shards(
                index, child, inner, group_settings, names, seen, local, loading
            )
        records = {
            name: ShardRecord(
                shard.child,
                shard.group,
                shard.start,
                shard.end,
                {key: tensor.dtype for key, tensor in shard.fields.items()},
                shard.step,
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
            (records, groups, scalers, classes, seen, transport_id),
        )

    def _component(self, groups, schema, *, loading):
        names = _allocate_staging(self.parameters, schema, self.topology, self.staging)

        def describe(key, tensor, _ctx, _mesh):
            name = names[key]
            shape, tp = self.layouts[name]
            dp = Shard(0) if self.parameters[name].ndim else Replicate()
            return NaiveDTensor(
                GlobalTensorMeta(
                    shape, runtime._DTYPES[tensor.dtype], tensor.element_size()
                ),
                [tp, dp],
                self.mesh,
            )

        result = runtime.build_component(
            "optimizer",
            self.staging,
            {"param_groups": groups, _SCHEMA: schema},
            self.ctx,
            describe=describe,
            loading=loading,
        )
        result.logical_shapes = {
            key: [] for key, name in names.items() if self.parameters[name].ndim == 0
        }
        result.shape_hints = {
            key: self.shape_hints[name]
            for key, name in names.items()
            if name in self.shape_hints
        }
        return result

    def _transfers(self, parameters, loading):
        size = self.topology.dp_size
        for name, settings in parameters.items():
            yield from _parameter_transfers(
                name,
                settings["fields"],
                self.parameters[name].shape,
                size,
                self.records,
                loading,
            )

    def _exchange(self, source, destination, schema, *, loading):
        group, device = self.transport
        rank, size = self.topology.dp_rank, self.topology.dp_size

        plans = runtime._collective(
            self.ctx,
            lambda: _exchange_plans(
                self._transfers(schema["parameters"], loading),
                source,
                destination,
                rank,
                size,
                device,
            ),
            label="Megatron optimizer exchange allocation",
        )
        guard = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with torch.no_grad(), guard:
            _run_exchange(plans, group, size)

    def save_component(self) -> Component:
        def prepare():
            return self._component(self.groups, self.schema, loading=False), {
                f"state.{name}.{field}": tensor.detach().to("cpu").contiguous()
                for name, shard in self.local.items()
                for field, tensor in shard.fields.items()
            }

        component, source = runtime._collective(
            self.ctx, prepare, label="Megatron optimizer save staging"
        )
        self._exchange(source, self.staging, self.schema, loading=False)
        return component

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
        current = self.schema["grad_scalers"]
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
        component = self._component(groups, schema, loading=True)
        if field_keys != self.staging.keys() | {"param_groups", _SCHEMA}:
            raise ValueError(
                "Megatron optimizer tensor inventory differs from the checkpoint"
            )
        index = next(i for i, c in enumerate(state.components) if c.name == "optimizer")
        self.saved_groups, self.saved_schema = matched_groups, schema
        state.components[index] = component
        return component

    def _prepare_restore(self):
        destination = {}
        slots = {}
        for name, shard in self.local.items():
            record = self.saved_schema["parameters"][name]
            existing = self.children[shard.child].optimizer.state.get(shard.master, {})
            group = self.saved_groups[shard.child][shard.group]
            slots[name] = _restore_slots(
                name, shard, record, existing, group, destination
            )
        return destination, slots

    @torch.no_grad()
    def restore(self):
        destination, slots = runtime._collective(
            self.ctx, self._prepare_restore, label="Megatron optimizer restore staging"
        )
        self._exchange(self.staging, destination, self.saved_schema, loading=True)

        runtime._collective(
            self.ctx,
            lambda: _verify_aliases(self.local, destination),
            label="Megatron optimizer FP32 main_param validation",
        )
        for name, shard in self.local.items():
            _restore_shard(
                name,
                shard,
                slots[name],
                self.saved_schema["parameters"][name]["step"],
                destination,
                self.children[shard.child].optimizer.state,
            )
        for child, groups, scaler_state in zip(
            self.children,
            self.saved_groups,
            self.saved_schema["grad_scalers"],
            strict=True,
        ):
            _restore_child(child, groups, scaler_state)
