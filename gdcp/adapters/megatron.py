"""Megatron TP model tensors and ZeRO-1 optimizer checkpoints."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib import import_module
from itertools import chain
from typing import Any, cast

import torch
from torch.distributed.distributed_c10d import (
    all_gather_object,
    get_process_group_ranks,
    get_world_size,
)
from torch import Tensor, nn

from gdtensor.builder import (
    GlobalTensorMeta,
    NaiveDTensor,
    Replicate,
    Shard,
    StridedShard,
)
from gdtensor_conn.coord import GlooCoordinator, NcclCoordinator

from ..state import CheckpointState, RankContext
from . import _torch_runtime as runtime
from ._megatron_optimizer import OptimizerState, StreamingMegatronOptimizerAccessor
from .access_checks import owned_digest


_ABSENT = object()


@dataclass(frozen=True)
class Topology:
    tp_rank: int
    dp_rank: int
    tp_members: tuple[int, ...]
    dp_members: tuple[int, ...]

    @property
    def tp_size(self):
        return len(self.tp_members)

    @property
    def dp_size(self):
        return len(self.dp_members)


def gather[T](ctx: RankContext, value: T) -> list[T]:
    if ctx.world_size == 1:
        return [value]
    coordinator = ctx.coordinator
    assert isinstance(coordinator, (GlooCoordinator, NcclCoordinator))
    device = (
        torch.cuda.device(coordinator.device_index)
        if isinstance(coordinator, NcclCoordinator)
        else nullcontext()
    )
    reports = [value] * ctx.world_size
    with device:
        all_gather_object(reports, value, group=coordinator.group)
    return reports


def _unwrap_model(model: Any) -> tuple[nn.Module, nn.Module]:
    if isinstance(model, (list, tuple)):
        if len(model) != 1:
            raise NotImplementedError(
                "multiple model chunks / virtual pipeline parallelism is not supported"
            )
        model = model[0]
    if not isinstance(model, nn.Module):
        raise TypeError("Megatron checkpoint model must be a torch.nn.Module")
    outer = None
    current = model
    while True:
        bases = type(current).__mro__
        if any(
            "FullyShardedDataParallel" in base.__name__
            or "megatron_fsdp" in base.__module__
            for base in bases
        ):
            raise NotImplementedError("Megatron FSDP is not supported")
        names = {base.__name__ for base in bases}
        ddp = (
            hasattr(current, "ddp_config")
            or isinstance(getattr(current, "buffers", None), list)
            or "DistributedDataParallel" in names
        )
        wrapped = getattr(current, "module", None)
        if not isinstance(wrapped, nn.Module) or not (ddp or "Float16Module" in names):
            return outer if outer is not None else model, current
        if ddp and outer is None:
            outer = current
        current = wrapped


def _parallel_state():
    try:
        parallel_state = import_module("megatron.core.parallel_state")
    except ImportError:
        return None
    return parallel_state if parallel_state.model_parallel_is_initialized() else None


def _find_group(axis, sources, collections, optimizer, mpu):
    for collection in collections:
        group = getattr(collection, axis, None)
        if group is not None:
            return group
    for source in sources:
        group = getattr(source, f"{axis}_group", None)
        if group is not None:
            return group
    if axis == "dp":
        group = getattr(optimizer, "data_parallel_group", None)
        if group is not None:
            return group
    if mpu is None:
        return None
    if axis in ("gtp_remat", "expt_gtp_remat"):
        getter = getattr(
            mpu,
            "get_gtp_weight_remat_group"
            if axis == "gtp_remat"
            else "get_expert_gtp_weight_remat_group",
            None,
        )
        return getter(check_initialized=False) if getter is not None else None
    getters = {
        "tp": mpu.get_tensor_model_parallel_group,
        "dp": mpu.get_data_parallel_group,
        "pp": mpu.get_pipeline_model_parallel_group,
        "ep": mpu.get_expert_model_parallel_group,
        "cp": mpu.get_context_parallel_group,
    }
    return getters[axis]()


def _topology(ctx: RankContext, outer: Any, model: Any, optimizer: Any) -> Topology:
    sources = (outer, model, optimizer)
    collections = [getattr(source, "pg_collection", None) for source in sources]
    mpu = _parallel_state()

    for axis in ("pp", "ep", "cp", "gtp_remat", "expt_gtp_remat"):
        group = _find_group(axis, sources, collections, optimizer, mpu)
        sizes = [getattr(source, f"{axis}_size", 1) for source in sources]
        if group is not None:
            sizes.append(get_world_size(group))
        if any(size > 1 for size in sizes):
            raise NotImplementedError(f"Megatron {axis.upper()} > 1 is not supported")
    tp, dp = (
        _find_group(axis, sources, collections, optimizer, mpu) for axis in ("tp", "dp")
    )
    if tp is None and dp is None and ctx.world_size > 1:
        raise ValueError("Megatron TP and DP process groups are missing")
    tp_members = (
        (ctx.global_rank,) if tp is None else tuple(get_process_group_ranks(tp))
    )
    dp_members = (
        (ctx.global_rank,) if dp is None else tuple(get_process_group_ranks(dp))
    )
    if len(tp_members) * len(dp_members) != ctx.world_size:
        raise ValueError("Megatron TP size times DP size must match process_group")
    return Topology(
        tp_members.index(ctx.global_rank),
        dp_members.index(ctx.global_rank),
        tp_members,
        dp_members,
    )


def _mesh(ctx: RankContext, topology: Topology):
    reports = gather(ctx, (ctx.rank, topology))
    cells = {}
    for rank, record in reports:
        coord = (record.tp_rank, record.dp_rank)
        if (record.tp_size, record.dp_size) != (
            topology.tp_size,
            topology.dp_size,
        ) or coord in cells:
            raise ValueError("inconsistent Megatron TP/DP grid")
        cells[coord] = rank
    members = ctx.global_ranks or tuple(range(ctx.world_size))
    for rank, record in reports:
        if (
            tuple(members[cells[t, record.dp_rank]] for t in range(record.tp_size))
            != record.tp_members
            or tuple(members[cells[record.tp_rank, d]] for d in range(record.dp_size))
            != record.dp_members
            or members[cells[record.tp_rank, record.dp_rank]] != members[rank]
        ):
            raise ValueError("Megatron process groups disagree on TP/DP grid ordering")
    ranks = tuple(
        cells[t, d] for t in range(topology.tp_size) for d in range(topology.dp_size)
    )
    return runtime._local_mesh(
        ranks, (topology.tp_size, topology.dp_size), ctx.world_size
    ), cells


def _parameter_layout(name, tensor, parameter, gated, tp_size):
    if parameter is None:
        return list(tensor.shape) or [1], Replicate()
    if parameter.shape != tensor.shape:
        raise ValueError(f"{name}: model state tensor differs from its parameter shape")
    shape = list(parameter.shape) or [1]
    if not getattr(parameter, "tensor_model_parallel", False):
        return shape, Replicate()
    dim = int(getattr(parameter, "partition_dim", 0))
    stride = int(getattr(parameter, "partition_stride", 1))
    if not 0 <= dim < parameter.ndim or stride not in (1, 2):
        raise NotImplementedError(f"{name}: unsupported Megatron TP partition")
    stride = 2 if id(parameter) in gated else stride
    if parameter.shape[dim] % stride:
        raise ValueError(
            f"{name}: local TP dimension must be divisible by stride {stride}"
        )
    shape[dim] *= tp_size
    return shape, Shard(dim) if stride == 1 else StridedShard(dim, stride)


def _model_tensors(model: nn.Module, tp_size: int):
    gated, vocab = set(), set()
    for _, module in model.named_modules():
        config = getattr(module, "config", None)
        if (
            getattr(config, "num_moe_experts", None)
            or (getattr(config, "expert_tensor_parallel_size", None) or 1) > 1
        ):
            raise NotImplementedError(
                "Megatron MoE / expert parallelism is not supported"
            )
        groups = getattr(config, "num_query_groups", None)
        if groups is not None and (groups < tp_size or groups % tp_size):
            raise NotImplementedError(
                f"Megatron num_query_groups={groups} is incompatible with tp_size={tp_size}"
            )
        fc1 = getattr(module, "linear_fc1", None)
        if fc1 is not None and getattr(config, "gated_linear_unit", False):
            gated.update(
                id(p)
                for p in (getattr(fc1, "weight", None), getattr(fc1, "bias", None))
                if isinstance(p, Tensor)
            )
        if type(module).__name__ == "VocabParallelEmbedding":
            vocab.add(id(getattr(module, "weight", None)))

    values = model.state_dict()
    parameters: dict[str, nn.Parameter] = {}
    canonical = {}
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if name not in values:
            continue
        first = canonical.setdefault(id(parameter), name)
        if first == name:
            parameters[name] = parameter
        else:
            aliases[name] = first

    tensors = {}
    layouts = {}
    vocab_keys = set()
    for name, tensor in values.items():
        extra = name.rsplit(".", 1)[-1] == "_extra_state"
        if extra and tensor is None:
            continue
        if extra:
            raise NotImplementedError(
                f"{name}: TransformerEngine _extra_state is not supported"
            )
        if name in aliases:
            continue
        if not isinstance(tensor, Tensor):
            raise NotImplementedError(f"{name}: non-tensor Megatron model state")
        tensors[name] = tensor
        parameter = parameters.get(name)
        if parameter is not None and (
            id(parameter) in vocab
            or getattr(parameter, "is_embedding_or_output_parameter", False)
        ):
            vocab_keys.add(name)
        layouts[name] = _parameter_layout(name, tensor, parameter, gated, tp_size)
    return tensors, parameters, aliases, layouts, vocab_keys


def _component_replicas(component):
    request = component.data_request
    assert request is not None
    for named in component.table.named_d_tensors:
        key = named.global_tensor_id
        intervals = request.ownership[key]
        layout = runtime.naive_of(named)
        if intervals and any(
            size > 1 and type(placement) is Replicate
            for size, placement in zip(
                layout.mesh.shape, layout.placements, strict=True
            )
        ):
            yield component, key, intervals, request.tensors[key]


def _verify_replicas(components, ctx: RankContext, name: str):
    if ctx.world_size == 1:
        return
    if name == "optimizer":
        accessor = next(
            (component.accessor for component in components if component.name == name),
            None,
        )
        if isinstance(accessor, StreamingMegatronOptimizerAccessor):
            accessor.optimizer.verify_replicas()
            return

    candidates = runtime._collective(
        ctx,
        lambda: [
            candidate
            for component in components
            if component.name == name
            for candidate in _component_replicas(component)
        ],
        label="Megatron replica layout",
    )
    if ctx.coordinator is not None and ctx.coordinator.vote(not candidates):
        return

    def report():
        return {
            (key, intervals): (
                tuple(tensor.shape),
                tensor.dtype,
                owned_digest(component, key),
            )
            for component, key, intervals, tensor in candidates
        }

    reports = gather(
        ctx, runtime._collective(ctx, report, label="Megatron replica digest")
    )
    first = {}
    for ownership, value in chain.from_iterable(record.items() for record in reports):
        if first.setdefault(ownership, value) != value:
            raise ValueError(f"Megatron {name} replica differs for {ownership[0]}")


def _validate_request(checkpoint_state, ctx, common_only):
    if not isinstance(checkpoint_state, dict):
        raise TypeError("Megatron checkpoint_state must be a dict")
    unknown = checkpoint_state.keys() - {"model", "optimizer", "extra_state"}
    if unknown:
        raise NotImplementedError(f"Megatron checkpoint_state key {sorted(unknown)[0]}")
    extra = checkpoint_state.get("extra_state")
    if isinstance(extra, dict) and "loader_ckpt" in extra:
        raise NotImplementedError("loader_ckpt is not supported")
    if common_only:
        return None
    if "optimizer" in checkpoint_state and "model" not in checkpoint_state:
        raise ValueError("Megatron optimizer requires model")
    if "model" not in checkpoint_state:
        return None
    outer, model = _unwrap_model(checkpoint_state["model"])
    optimizer = checkpoint_state.get("optimizer")
    topology = _topology(ctx, outer, model, optimizer)
    sync = cast(Callable[..., None] | None, getattr(outer, "start_param_sync", None))
    if not getattr(
        getattr(outer, "ddp_config", None), "param_sync_via_bucket_group", True
    ):
        sync = None
    return model, topology, sync, outer


def _sync_parameters(sync, outer):
    sync(force_sync=True)
    reset = getattr(outer, "reset_param_sync_dispatch_state", None)
    if callable(reset):
        reset()


def _should_sync(tensors, data_accessor, ctx):
    if data_accessor is None:
        return True
    all_meta = all(tensor.device.type == "meta" for tensor in tensors.values())
    if ctx.coordinator is not None:
        all_meta = ctx.coordinator.vote(all_meta)
    return not all_meta


class MegatronAdapter:
    def __init__(self, *, loading=False, common_only=False, data_accessor=None):
        self.loading = loading
        self.common_only = common_only
        self.data_accessor = data_accessor
        self.optimizer: OptimizerState | None = None
        self.aliases: dict[str, str] = {}
        self.extra: Any = _ABSENT

    def describe(self, checkpoint_state, ctx: RankContext) -> CheckpointState:
        local = runtime._collective(
            ctx,
            lambda: _validate_request(checkpoint_state, ctx, self.common_only),
            label="Megatron model preparation",
        )
        intent = (
            local is not None,
            not self.common_only and "optimizer" in checkpoint_state,
            self.common_only,
            self.data_accessor is not None,
            local is not None and local[2] is not None,
            self.loading,
        )
        if any(other != intent for other in gather(ctx, intent)):
            raise ValueError(
                "ranks disagree on Megatron checkpoint components or DDP wrappers"
            )
        state = CheckpointState(framework="megatron")
        if local is not None:
            state.components.extend(self._describe_model(checkpoint_state, ctx, local))
        if "extra_state" in checkpoint_state or self.common_only:
            state.rank_state["extra_state"] = (
                b""
                if self.loading
                else runtime.encode_extra_state(checkpoint_state["extra_state"])
            )
        return state

    def _describe_model(self, checkpoint_state, ctx, local):
        model, topology, sync, outer = local
        mesh, cells = _mesh(ctx, topology)
        tensors, parameters, self.aliases, layouts, vocab_keys = runtime._collective(
            ctx,
            lambda: _model_tensors(model, topology.tp_size),
            label="Megatron model layout preparation",
        )

        # The optimizer's split sizes depend on the ordered TP-local
        # geometry. Check it before any rank builds its exchange schedule.
        layout_signature = runtime._collective(
            ctx,
            lambda: sha256(
                runtime.desc.json_bytes(
                    (
                        list(parameters),
                        self.aliases,
                        [
                            (
                                key,
                                list(tensor.shape),
                                shape,
                                str(tensor.dtype),
                                runtime.core._placement_schema(placement),
                            )
                            for key, tensor in tensors.items()
                            for shape, placement in (layouts[key],)
                        ],
                    )
                )
            ).digest(),
            label="Megatron model layout signature",
        )
        if any(other != layout_signature for other in gather(ctx, layout_signature)):
            raise ValueError("ranks disagree on the ordered Megatron model layout")

        shape_hints = {
            key: "padded vocabulary size changed; use the same padded vocabulary size across TP sizes"
            for key in vocab_keys
        }
        if "optimizer" in checkpoint_state:
            self.optimizer = OptimizerState(
                checkpoint_state["optimizer"],
                parameters,
                layouts,
                shape_hints,
                topology,
                mesh,
                cells,
                ctx,
                gather,
                self.loading,
                data_accessor=self.data_accessor,
            )

        # Shape and optimizer discovery use live references. Finish parameter
        # gathers before accessing their values or writing any load data.
        if sync is not None and _should_sync(tensors, self.data_accessor, ctx):
            runtime._collective(
                ctx,
                lambda: _sync_parameters(sync, outer),
                label="Megatron parameter sync",
            )

        def describe(key, value, _ctx, _mesh):
            shape, placement = layouts[key]
            return NaiveDTensor(
                GlobalTensorMeta(
                    shape, runtime._DTYPES[value.dtype], value.element_size()
                ),
                [placement, Replicate()],
                mesh,
            )

        model_component = runtime._collective(
            ctx,
            lambda: runtime.build_component(
                "model",
                tensors,
                {"aliases": self.aliases, "_gdcp_megatron_model": 1},
                ctx,
                describe=describe,
                aliases=self.aliases,
                data_accessor=self.data_accessor,
                loading=self.loading,
            ),
            label="Megatron model access preparation",
        )
        model_component.shape_hints = shape_hints
        if self.optimizer is None:
            return [model_component]
        if self.loading:
            placeholder = runtime.build_component(
                "optimizer", {}, {}, ctx, describe=describe
            )
            return [model_component, placeholder]
        return [model_component, self.optimizer.save_component()]

    def optimizer_validator(self, checkpoint_state, state, ctx):
        if self.optimizer is None:
            return None
        return partial(self.optimizer.prepare_load, state)

    def prepare_restore(self, checkpoint_state, objects):
        if "model" not in checkpoint_state or self.common_only:
            return
        model_objects = objects.get("model", {})
        if model_objects.get("_gdcp_megatron_model") != 1:
            raise ValueError("checkpoint lacks GDCP Megatron model schema version 1")
        if model_objects.get("aliases", {}) != self.aliases:
            raise ValueError(
                "Megatron tied parameter aliases do not match the checkpoint"
            )

    def prepare_rank_state(self, blobs):
        if "extra_state" in blobs:
            self.extra = runtime.decode_extra_state(blobs["extra_state"])

    def restore(self, checkpoint_state, loaded):
        if self.optimizer is not None:
            self.optimizer.restore()
        if self.extra is not _ABSENT:
            checkpoint_state["extra_state"] = self.extra


def _prepare_save_state(
    checkpoint_state, ctx, route, dtype, data_accessor, check_model
):
    return (
        MegatronAdapter(data_accessor=data_accessor).describe(checkpoint_state, ctx),
        None,
        None,
    )


def save_checkpoint(path, checkpoint_state, global_steps=None, **kwargs):
    return runtime.save_checkpoint(
        path,
        checkpoint_state,
        global_steps,
        prepare_save_state=_prepare_save_state,
        verify_model_replicas=partial(_verify_replicas, name="model"),
        verify_optimizer_replicas=lambda state, ctx: _verify_replicas(
            state.components, ctx, "optimizer"
        ),
        select_submesh_writers=runtime._select_submesh_writers,
        framework="megatron",
        **kwargs,
    )


def load_checkpoint(path, checkpoint_state, common_only=False, **kwargs):
    return runtime.load_checkpoint(
        path,
        checkpoint_state,
        common_only,
        adapter_factory=MegatronAdapter,
        allow_native_formats=False,
        **kwargs,
    )
