"""Megatron model tensors and Adam optimizer checkpoints."""

from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib import import_module
from itertools import chain, product
from math import prod
from typing import Any, cast

import torch
from torch.distributed.distributed_c10d import (
    all_gather_object,
    get_process_group_ranks,
    get_world_size,
)
from torch import Tensor, nn

from gdtensor.builder import (
    ComputeMesh,
    GlobalTensorMeta,
    NaiveDTensor,
    Replicate,
    Shard,
    StridedShard,
)
from gdtensor_conn.coord import GlooCoordinator, NcclCoordinator

from ..state import CheckpointState, RankContext
from . import _torch_runtime as runtime
from ._megatron_optimizer import (
    OptimizerState,
    ReplicatedMegatronOptimizerAccessor,
    StreamingMegatronOptimizerAccessor,
)
from .access_checks import owned_digest


_ABSENT = object()
_EMBEDDING = "embedding.word_embeddings.weight"
_OUTPUT = "output_layer.weight"


@dataclass(frozen=True)
class Topology:
    tp_members: tuple[int, ...]
    pp_members: tuple[int, ...]
    cp_members: tuple[int, ...]
    dp_members: tuple[int, ...]
    dp_cp_members: tuple[int, ...]
    embd_members: tuple[int, ...] | None
    global_rank: int
    ep_members: tuple[int, ...]
    etp_members: tuple[int, ...]
    edp_members: tuple[int, ...]
    optimizer_instances: int | None = None

    @property
    def tp_size(self):
        return len(self.tp_members)

    @property
    def pp_size(self):
        return len(self.pp_members)

    @property
    def dp_cp_size(self):
        return len(self.dp_cp_members)

    @property
    def tp_rank(self):
        return self.tp_members.index(self.global_rank)

    @property
    def pp_rank(self):
        return self.pp_members.index(self.global_rank)

    @property
    def dp_cp_rank(self):
        return self.dp_cp_members.index(self.global_rank)

    @property
    def ep_size(self):
        return len(self.ep_members)

    @property
    def ep_rank(self):
        return self.ep_members.index(self.global_rank)

    @property
    def etp_size(self):
        return len(self.etp_members)

    @property
    def etp_rank(self):
        return self.etp_members.index(self.global_rank)

    @property
    def edp_size(self):
        return len(self.edp_members)

    @property
    def edp_rank(self):
        return self.edp_members.index(self.global_rank)


@dataclass(frozen=True)
class TensorSpec:
    local_shape: tuple[int, ...]
    dtype: torch.dtype
    shape: list[int]
    tp: Replicate | Shard | StridedShard
    vocab: bool
    domain: str = "dense"

    def layout(
        self, owners, mesh, *, optimizer=False, replica_count=None, distributed=True
    ):
        placement = (
            Shard(0) if optimizer and distributed and self.local_shape else Replicate()
        )
        axes: list[Replicate | Shard | StridedShard] = [self.tp, placement]
        if (len(owners) if replica_count is None else replica_count) > 1:
            axes.insert(0, Replicate())
        dtype = torch.float32 if optimizer else self.dtype
        return NaiveDTensor(
            GlobalTensorMeta(self.shape, runtime._DTYPES[dtype], dtype.itemsize),
            axes,
            mesh,
        )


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


def _iter_groups(axis, sources, collections):
    names = ("expt_tp", "etp") if axis == "etp" else (axis,)
    for name in names:
        for collection in collections:
            group = getattr(collection, name, None)
            if group is not None:
                yield group
        for source in sources:
            group = getattr(source, f"{name}_group", None)
            if group is not None:
                yield group


def _find_group(axis, sources, collections, mpu):
    for group in _iter_groups(axis, sources, collections):
        return group
    if mpu is None:
        return None
    getters = {
        "tp": "get_tensor_model_parallel_group",
        "dp": "get_data_parallel_group",
        "pp": "get_pipeline_model_parallel_group",
        "ep": "get_expert_model_parallel_group",
        "etp": "get_expert_tensor_parallel_group",
        "expt_dp": "get_expert_data_parallel_group",
        "cp": "get_context_parallel_group",
        "embd": "get_embedding_group",
        "pos_embd": "get_position_embedding_group",
        "gtp_remat": "get_gtp_weight_remat_group",
        "expt_gtp_remat": "get_expert_gtp_weight_remat_group",
    }
    getter = getattr(mpu, getters[axis], None)
    if getter is None:
        return None
    if axis == "expt_dp":
        try:
            return getter(with_gtp_remat=False, check_initialized=False)
        except TypeError:
            return getter(check_initialized=False)
    if axis in (
        "embd",
        "pos_embd",
        "ep",
        "etp",
        "gtp_remat",
        "expt_gtp_remat",
    ):
        return getter(check_initialized=False)
    return getter()


def _group_members(group, global_rank):
    members = (global_rank,) if group is None else tuple(get_process_group_ranks(group))
    if global_rank not in members:
        raise ValueError("Megatron process group excludes the current checkpoint rank")
    return members


def _topology(ctx: RankContext, chunks, optimizer: Any) -> Topology:
    sources = (
        *chain.from_iterable(chunks),
        optimizer,
        *getattr(optimizer, "chained_optimizers", ()),
    )
    collections = [getattr(source, "pg_collection", None) for source in sources]
    mpu = _parallel_state()

    for axis in ("gtp_remat", "expt_gtp_remat", "pos_embd"):
        advertised = list(_iter_groups(axis, sources, collections))
        group = (
            advertised[0]
            if advertised
            else _find_group(axis, sources, collections, mpu)
        )
        all_groups = advertised or ([group] if group is not None else [])
        size_attrs = {
            "gtp_remat": ("gtp_weight_remat_size", "gtp_remat_size"),
            "expt_gtp_remat": (
                "expert_gtp_weight_remat_size",
                "expert_gtp_remat_size",
                "expt_gtp_remat_size",
            ),
            "pos_embd": ("pos_embd_size",),
        }[axis]
        if any(get_world_size(g) > 1 for g in all_groups) or any(
            (getattr(obj, attr, None) or 1) > 1
            for source in sources
            for obj in (source, getattr(source, "config", None))
            if obj is not None
            for attr in size_attrs
        ):
            raise NotImplementedError(f"Megatron {axis.upper()} > 1 is not supported")
    instances = [
        count
        for source in sources
        if (config := getattr(source, "ddp_config", None)) is not None
        and (count := getattr(config, "num_distributed_optimizer_instances", None))
        is not None
    ]
    if instances and any(
        type(count) is not int or count < 1 or count != instances[0]
        for count in instances
    ):
        raise ValueError("Megatron DDP configurations disagree on optimizer instances")

    groups = {
        axis: _find_group(axis, sources, collections, mpu)
        for axis in ("tp", "pp", "cp", "dp", "embd", "ep", "etp", "expt_dp")
    }
    for axis in ("pp", "cp"):
        if groups[axis] is None and any(
            getattr(source, f"{axis}_size", 1) > 1 for source in sources
        ):
            raise NotImplementedError(
                f"Megatron {axis.upper()} requires its process group"
            )

    dp_cp = next(
        (
            group
            for collection in collections
            if (group := getattr(collection, "dp_cp", None)) is not None
        ),
        None,
    )
    if dp_cp is None and mpu is not None:
        dp_cp = mpu.get_data_parallel_group(with_context_parallel=True)
    if dp_cp is None and (groups["cp"] is None or get_world_size(groups["cp"]) == 1):
        dp_cp = groups["dp"]
    if dp_cp is None:
        dp_cp = getattr(optimizer, "data_parallel_group", None)

    # Older dense wrappers may expose no expert process groups.
    if all(groups[axis] is None for axis in ("ep", "etp", "expt_dp")):
        groups["etp"], groups["expt_dp"] = groups["tp"], dp_cp

    members = {
        axis: _group_members(group, ctx.global_rank) for axis, group in groups.items()
    }
    dp_cp_members = _group_members(dp_cp, ctx.global_rank)
    for axis in ("tp", "pp", "cp", "dp", "embd", "ep", "etp", "expt_dp"):
        for group in _iter_groups(axis, sources, collections):
            if _group_members(group, ctx.global_rank) != members[axis]:
                raise ValueError(
                    f"Megatron model chunks disagree on {axis.upper()} process group membership"
                )
    for collection in collections:
        if (group := getattr(collection, "dp_cp", None)) is not None and (
            _group_members(group, ctx.global_rank) != dp_cp_members
        ):
            raise ValueError(
                "Megatron model chunks disagree on DP_CP process group membership"
            )
    topology = Topology(
        members["tp"],
        members["pp"],
        members["cp"],
        members["dp"],
        dp_cp_members,
        members["embd"] if groups["embd"] is not None else None,
        ctx.global_rank,
        members["ep"],
        members["etp"],
        members["expt_dp"],
        instances[0] if instances else None,
    )
    if len(chunks) > 1 and topology.pp_size == 1:
        raise NotImplementedError(
            "Megatron virtual pipeline parallelism requires PP > 1"
        )
    if topology.dp_cp_size != len(topology.dp_members) * len(topology.cp_members):
        raise ValueError("Megatron DP_CP size must equal DP size times CP size")
    if topology.pp_size * topology.tp_size * topology.dp_cp_size != ctx.world_size:
        raise ValueError(
            "Megatron PP size times TP size times DP_CP size must match process_group"
        )
    if (
        topology.ep_size * topology.etp_size * topology.edp_size
        != topology.dp_cp_size * topology.tp_size
        or topology.pp_size * topology.ep_size * topology.etp_size * topology.edp_size
        != ctx.world_size
    ):
        raise ValueError("Megatron PP/EP/ETP/EDP grid must match the dense grid size")
    return topology


def _validate_dp_cp(records):
    first = records[0]
    grid = {}
    for record in records:
        coord = (
            record.dp_members.index(record.global_rank),
            record.cp_members.index(record.global_rank),
        )
        if (
            len(record.dp_members) != len(first.dp_members)
            or len(record.cp_members) != len(first.cp_members)
            or coord in grid
        ):
            raise ValueError("inconsistent Megatron DP/CP decomposition")
        grid[coord] = record
    for (d, c), record in grid.items():
        if record.dp_members != tuple(
            grid[i, c].global_rank for i in range(len(first.dp_members))
        ) or record.cp_members != tuple(
            grid[d, i].global_rank for i in range(len(first.cp_members))
        ):
            raise ValueError("Megatron DP/CP groups do not decompose DP_CP")


def _stage_meshes(ctx: RankContext, topology: Topology):
    reports = gather(ctx, topology)
    axes = (topology.pp_size, topology.tp_size, topology.dp_cp_size)
    dp_cp_axes = (len(topology.dp_members), len(topology.cp_members))
    cells = {}
    members = ctx.global_ranks or tuple(range(ctx.world_size))
    for rank, record in enumerate(reports):
        coord = (record.pp_rank, record.tp_rank, record.dp_cp_rank)
        if (
            (record.pp_size, record.tp_size, record.dp_cp_size) != axes
            or (len(record.dp_members), len(record.cp_members)) != dp_cp_axes
            or record.global_rank != members[rank]
            or coord in cells
        ):
            raise ValueError("inconsistent Megatron PP/TP/DP_CP grid")
        cells[coord] = rank

    for (p, t, d), rank in cells.items():
        record = reports[rank]
        if (
            record.pp_members != tuple(members[cells[i, t, d]] for i in range(axes[0]))
            or record.tp_members
            != tuple(members[cells[p, i, d]] for i in range(axes[1]))
            or record.dp_cp_members
            != tuple(members[cells[p, t, i]] for i in range(axes[2]))
        ):
            raise ValueError(
                "Megatron process groups disagree on PP/TP/DP_CP grid ordering"
            )
        if d == 0:
            _validate_dp_cp([reports[cells[p, t, i]] for i in range(axes[2])])
    expert_axes = (
        topology.pp_size,
        topology.ep_size,
        topology.etp_size,
        topology.edp_size,
    )
    expert_cells = {}
    for rank, record in enumerate(reports):
        coord = (record.pp_rank, record.ep_rank, record.etp_rank, record.edp_rank)
        if (
            record.pp_size,
            record.ep_size,
            record.etp_size,
            record.edp_size,
        ) != expert_axes or coord in expert_cells:
            raise ValueError("inconsistent Megatron PP/EP/ETP/EDP grid")
        expert_cells[coord] = rank
    for (p, e, t, d), rank in expert_cells.items():
        record = reports[rank]
        if (
            record.pp_members
            != tuple(members[expert_cells[i, e, t, d]] for i in range(expert_axes[0]))
            or record.ep_members
            != tuple(members[expert_cells[p, i, t, d]] for i in range(expert_axes[1]))
            or record.etp_members
            != tuple(members[expert_cells[p, e, i, d]] for i in range(expert_axes[2]))
            or record.edp_members
            != tuple(members[expert_cells[p, e, t, i]] for i in range(expert_axes[3]))
        ):
            raise ValueError(
                "Megatron process groups disagree on PP/EP/ETP/EDP grid ordering"
            )
    if (
        topology.ep_size == 1
        and topology.etp_size == topology.tp_size
        and any(rank != expert_cells[p, 0, t, d] for (p, t, d), rank in cells.items())
    ):
        raise ValueError("Megatron dense and expert grids disagree for EP=1 and ETP=TP")
    return cells, expert_cells, reports


def _tensor_mesh(owners, cells, shape, world_size) -> ComputeMesh:
    ranks = tuple(
        cells[p, t, d] for p, t, d in product(owners, range(shape[0]), range(shape[1]))
    )
    return runtime._local_mesh(
        ranks, (len(owners), *shape) if len(owners) > 1 else shape, world_size
    )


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


def _attention_layout(module, config, tp_size):
    groups = getattr(config, "num_query_groups", None)
    if groups is None:
        return
    heads = getattr(config, "num_attention_heads", 0)
    if (
        groups <= 0
        or heads <= 0
        or heads % groups
        or heads % tp_size
        or (groups % tp_size and tp_size % groups)
    ):
        raise NotImplementedError(
            f"Megatron num_query_groups={groups} is incompatible with tp_size={tp_size}"
        )
    qkv = getattr(module, "linear_qkv", None)
    if qkv is None:
        return
    gate = heads if getattr(config, "attention_output_gate", False) else 0
    width = (heads + 2 * groups + gate) * config.kv_channels
    for field in ("weight", "bias"):
        param = getattr(qkv, field, None)
        if param is not None and (
            not param.ndim
            or param.shape[0] * tp_size != width
            or not getattr(param, "tensor_model_parallel", False)
            or getattr(param, "partition_dim", 0) != 0
            or getattr(param, "partition_stride", 1) != 1
        ):
            raise ValueError(
                f"linear_qkv.{field}: invalid Megatron TP output width or partition"
            )


def _chunk_layout(model, tp_size):
    gated, vocab = set(), set()
    layers, experts = {}, {}
    for path, module in model.named_modules():
        config = getattr(module, "config", None)
        if getattr(config, "hierarchical_context_parallel_sizes", None):
            raise NotImplementedError(
                "Megatron hierarchical context parallelism is not supported"
            )
        if (
            getattr(config, "gtp_weight_remat_size", None)
            or getattr(config, "gtp_remat_size", None)
            or 1
        ) > 1:
            raise NotImplementedError(
                "Megatron GTP rematerialization is not supported"
            )
        if (
            getattr(config, "expert_gtp_weight_remat_size", None)
            or getattr(config, "expert_gtp_remat_size", None)
            or 1
        ) > 1:
            raise NotImplementedError(
                "Megatron expert GTP rematerialization is not supported"
            )
        if getattr(config, "moe_latent_size", None):
            raise NotImplementedError(
                "Megatron MoE latent projections are not supported"
            )
        if type(module).__name__ == "MoELayer" or (
            hasattr(module, "local_expert_indices") and hasattr(module, "experts")
        ):
            expert_module = getattr(module, "experts", None)
            if type(expert_module).__name__ != "SequentialMLP":
                raise NotImplementedError(
                    f"{path}: Megatron MoE experts must use SequentialMLP, got "
                    f"{type(expert_module).__name__}"
                )
            local_experts = getattr(expert_module, "local_experts", None)
            indices = tuple(module.local_expert_indices)
            if (
                not isinstance(local_experts, nn.ModuleList)
                or len(indices) != len(local_experts)
                or len(set(indices)) != len(indices)
                or any(type(index) is not int or index < 0 for index in indices)
            ):
                raise ValueError(f"{path}: invalid Megatron local_expert_indices")
            if any(
                getattr(module, attr, None) is not None
                for attr in (
                    "fc1_latent_proj",
                    "fc2_latent_proj",
                    "latent_proj",
                )
            ):
                raise NotImplementedError(
                    "Megatron MoE latent projections are not supported"
                )
            experts[path] = (indices, getattr(config, "num_moe_experts", None))
        if (
            getattr(config, "mtp_num_layers", None)
            or getattr(module, "mtp_num_layers", None)
            or getattr(module, "mtp_process", False)
        ):
            raise NotImplementedError("Megatron MTP is not supported")
        _attention_layout(module, config, tp_size)
        fc1 = getattr(module, "linear_fc1", None)
        if fc1 is not None and getattr(config, "gated_linear_unit", False):
            gated.update(
                id(p)
                for p in (getattr(fc1, "weight", None), getattr(fc1, "bias", None))
                if isinstance(p, Tensor)
            )
        if type(module).__name__ == "VocabParallelEmbedding":
            vocab.add(id(getattr(module, "weight", None)))
        number = getattr(module, "layer_number", None)
        parent, _, index = path.rpartition(".")
        if (
            type(number) is int
            and number > 0
            and parent.rsplit(".", 1)[-1] == "layers"
            and index.isdecimal()
        ):
            layers[path] = (f"{parent}.{number - 1}", number - 1)
    return gated, vocab, layers, experts


def _canonical_key(name, layers, rename_output):
    if rename_output and name == _OUTPUT:
        return _EMBEDDING
    prefix = name
    while "." in prefix:
        prefix = prefix.rsplit(".", 1)[0]
        if prefix in layers:
            return layers[prefix][0] + name[len(prefix) :]
    return name


def _expert_key(name, prefixes):
    prefix = name
    while "." in prefix:
        prefix = prefix.rsplit(".", 1)[0]
        if prefix in prefixes:
            return prefixes[prefix] + name[len(prefix) :]
    return None


def _tie_flags(chunks):
    flags = set()
    for _, model in chunks:
        share = getattr(model, "share_embeddings_and_output_weights", None)
        if share is not None:
            flags.add(bool(share))
        output = getattr(getattr(model, "output_layer", None), "weight", None)
        if getattr(output, "shared_embedding", False) or getattr(
            output, "shared", False
        ):
            flags.add(True)
    return flags


def _model_tensors(chunks, topology, tied):
    tensors: dict[str, Tensor] = {}
    parameters: dict[str, nn.Parameter] = {}
    canonical, domains = {}, {}
    aliases = {}
    specs = {}
    origins = {}
    layer_indices = []
    embedding_keys = set()
    chunk_signatures, expert_signatures, expert_indices = [], [], {}
    for _, model in chunks:
        gated, vocab, layers, experts = _chunk_layout(model, topology.tp_size)
        layer_indices.extend(index for _, index in layers.values())
        values = model.state_dict()
        raw_parameters = dict(model.named_parameters(remove_duplicate=False))
        prefixes = {}
        for path, (indices, total) in experts.items():
            # Canonicalize the layer before installing the global expert index.
            root = f"{path}.experts.local_experts" if path else "experts.local_experts"
            canonical_root = _canonical_key(root, layers, False)
            if canonical_root in expert_indices:
                raise ValueError(f"{canonical_root}: duplicate Megatron MoE layer")
            expert_indices[canonical_root] = (indices, total)
            prefixes.update(
                {
                    f"{root}.{i}": f"{canonical_root}.{index}"
                    for i, index in enumerate(indices)
                }
            )
        routed = {
            raw: name
            for raw in values
            if (name := _expert_key(raw, prefixes)) is not None
        }
        names = {
            raw: routed.get(raw) or _canonical_key(raw, layers, tied) for raw in values
        }
        for raw, parameter in raw_parameters.items():
            if (
                not getattr(parameter, "allreduce", True)
                and _expert_key(raw, prefixes) is None
            ):
                raise NotImplementedError(
                    f"{raw}: allreduce=False requires a SequentialMLP expert"
                )
            if raw in names:
                domain = "expert" if raw in routed else "dense"
                if domains.setdefault(id(parameter), domain) != domain:
                    raise ValueError(
                        f"{raw}: Megatron parameter alias crosses dense and expert owners"
                    )
                canonical.setdefault(id(parameter), names[raw])
        chunk_signatures.append(
            (tuple(layers.items()), tuple(raw for raw in values if raw not in routed))
        )
        expert_signatures.append(tuple(routed.items()))
        for raw, tensor in values.items():
            if raw.rsplit(".", 1)[-1] == "_extra_state":
                if tensor is None:
                    continue
                raise NotImplementedError(
                    f"{raw}: TransformerEngine _extra_state is not supported"
                )
            if not isinstance(tensor, Tensor):
                raise NotImplementedError(f"{raw}: non-tensor Megatron model state")
            name = names[raw]
            parameter = raw_parameters.get(raw)
            if raw in (_EMBEDDING, _OUTPUT) and parameter is not None:
                embedding_keys.add(raw)
            if name in origins:
                if parameter is not None and origins[name] is parameter:
                    continue
                raise ValueError(
                    f"{name}: duplicate Megatron canonical key within PP stage"
                )
            origins[name] = parameter
            if parameter is not None:
                first = canonical[id(parameter)]
                if first != name:
                    aliases[name] = first
                    continue
                parameters[name] = parameter
            tensors[name] = tensor
            shape, placement = _parameter_layout(
                name,
                tensor,
                parameter,
                gated,
                topology.etp_size if raw in routed else topology.tp_size,
            )
            specs[name] = TensorSpec(
                tuple(tensor.shape),
                tensor.dtype,
                shape,
                placement,
                parameter is not None
                and (
                    raw in (_EMBEDDING, _OUTPUT)
                    or id(parameter) in vocab
                    or getattr(parameter, "is_embedding_or_output_parameter", False)
                ),
                "expert" if raw in routed else "dense",
            )
    return (
        tensors,
        parameters,
        (
            (
                tuple(
                    (name, spec)
                    for name, spec in specs.items()
                    if spec.domain == "dense"
                ),
                tuple(name for name in parameters if specs[name].domain == "dense"),
                tuple(
                    (name, target)
                    for name, target in aliases.items()
                    if specs[target].domain == "dense"
                ),
                tuple(layer_indices),
                embedding_keys,
                tuple(chunk_signatures),
            ),
            (
                tuple(
                    (name, spec)
                    for name, spec in specs.items()
                    if spec.domain == "expert"
                ),
                tuple(name for name in parameters if specs[name].domain == "expert"),
                tuple(
                    (name, target)
                    for name, target in aliases.items()
                    if specs[target].domain == "expert"
                ),
                tuple(expert_signatures),
                expert_indices,
            ),
        ),
    )


def _agree_inventory(reports, grid, expert_grid, group_reports, topology, tied, ctx):
    specs = {}
    owners: dict[str, tuple[int, ...] | tuple[tuple[int, int], ...]] = {}
    aliases = {}
    layer_owners = {}
    last = topology.pp_size - 1
    for stage in range(topology.pp_size):
        dense, _, syncs, _ = reports[grid[stage, 0, 0]]
        if any(
            (reports[grid[stage, t, d]][0], reports[grid[stage, t, d]][2])
            != (dense, syncs)
            for t, d in product(range(topology.tp_size), range(topology.dp_cp_size))
        ):
            raise ValueError(
                "ranks disagree on the ordered Megatron model layout or DDP sync within a PP stage"
            )
        local_specs, parameters, local_aliases, layers, embedding_keys, *_ = dense
        if tied:
            expected = (
                {_EMBEDDING} if stage == 0 else {_OUTPUT} if stage == last else set()
            )
            if expected != embedding_keys or (
                expected and _EMBEDDING not in parameters
            ):
                raise ValueError(
                    "Megatron tied embedding owners must be the first and last PP stages"
                )
        for index in layers:
            if index in layer_owners:
                raise ValueError(
                    f"Megatron canonical layer {index} has multiple owners"
                )
            layer_owners[index] = stage
        for name, spec in local_specs:
            if name in aliases or (name in specs and not (tied and name == _EMBEDDING)):
                raise ValueError(
                    f"{name}: duplicate Megatron canonical key across PP stages"
                )
            if specs.setdefault(name, spec) != spec:
                raise ValueError(f"{name}: Megatron tied embedding layouts disagree")
            existing = cast(tuple[int, ...], owners.get(name, ()))
            owners[name] = (*existing, stage)
        for name, canonical in local_aliases:
            if name in specs or name in aliases:
                raise ValueError(f"{name}: duplicate Megatron alias across PP stages")
            aliases[name] = canonical
        coverage = defaultdict(list)
        reference_paths = None
        for ep in range(topology.ep_size):
            expert = reports[expert_grid[stage, ep, 0, 0]][1]
            if any(
                reports[expert_grid[stage, ep, t, d]][1] != expert
                for t, d in product(range(topology.etp_size), range(topology.edp_size))
            ):
                raise ValueError(
                    "ranks disagree on ordered Megatron local_expert_indices or model layout within a PP/EP owner"
                )
            expert_specs, _, expert_aliases, _, indices = expert
            paths = {path: total for path, (_, total) in indices.items()}
            if reference_paths is not None and paths != reference_paths:
                raise ValueError("Megatron MoE layer inventory disagrees across EP")
            reference_paths = paths
            for path, (local_indices, _) in indices.items():
                coverage[path].extend(local_indices)
            for name, spec in expert_specs:
                if name in specs or name in aliases:
                    raise ValueError(f"{name}: duplicate Megatron canonical expert key")
                specs[name] = spec
                owners[name] = ((stage, ep),)
            for name, canonical in expert_aliases:
                if name in specs or name in aliases:
                    raise ValueError(
                        f"{name}: duplicate Megatron canonical expert alias"
                    )
                aliases[name] = canonical
        if reference_paths is not None:
            for path, indices in coverage.items():
                total = reference_paths[path]
                if sorted(indices) != list(
                    range(len(indices) if total is None else total)
                ):
                    raise ValueError(
                        f"{path}: Megatron local_expert_indices must partition global experts"
                    )
    if set(layer_owners) != set(range(len(layer_owners))):
        raise ValueError(
            "Megatron canonical layer indices must be contiguous from zero"
        )
    if tied:
        for (p, t, d), rank in grid.items():
            record = group_reports[rank]
            if record.embd_members is None:
                continue
            endpoints = {group_reports[grid[s, t, d]].global_rank for s in (0, last)}
            if p not in (0, last) or set(record.embd_members) != endpoints:
                raise ValueError(
                    "Megatron embedding group disagrees with the PP endpoints"
                )

    meshes: dict[tuple[int, ...] | tuple[tuple[int, int], ...], ComputeMesh] = {
        stages: _tensor_mesh(
            stages, grid, (topology.tp_size, topology.dp_cp_size), ctx.world_size
        )
        for stages in set(owners.values())
        if isinstance(stages[0], int)
    }
    for p, e in {
        stages[0] for stages in owners.values() if isinstance(stages[0], tuple)
    }:
        shape = (topology.etp_size, topology.edp_size)
        ranks = tuple(
            expert_grid[p, e, t, d] for t, d in product(*(range(n) for n in shape))
        )
        meshes[((p, e),)] = runtime._local_mesh(ranks, shape, ctx.world_size)
    return specs, owners, aliases, meshes


def _replica_factor(layout):
    return prod(
        size
        for size, placement in zip(layout.mesh.shape, layout.placements, strict=True)
        if type(placement) is Replicate
    )


def _component_replicas(component):
    request = component.data_request
    assert request is not None
    for named in component.table.named_d_tensors:
        key = named.global_tensor_id
        intervals = request.ownership[key]
        layout = runtime.naive_of(named)
        if intervals and _replica_factor(layout) > 1:
            yield component, key, intervals, request.tensors[key]


def _verify_replicas(components, ctx: RankContext, name: str):
    if ctx.world_size == 1:
        return
    optimizer_component = None
    if name == "optimizer":
        optimizer_component = next(
            (component for component in components if component.name == name), None
        )
        accessor = getattr(optimizer_component, "accessor", None)
        if isinstance(
            accessor,
            (StreamingMegatronOptimizerAccessor, ReplicatedMegatronOptimizerAccessor),
        ):
            accessor.optimizer.verify_replicas(accessor)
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
    counts = Counter()
    for ownership, value in chain.from_iterable(record.items() for record in reports):
        counts[ownership] += 1
        if first.setdefault(ownership, value) != value:
            raise ValueError(f"Megatron {name} replica differs for {ownership[0]}")
    if optimizer_component is not None:
        _check_accessor_replica_counts(optimizer_component, counts)


def _check_accessor_replica_counts(component, counts):
    factors = {
        named.global_tensor_id: _replica_factor(runtime.naive_of(named))
        for named in component.table.named_d_tensors
    }
    covered = Counter()
    for (key, intervals), count in counts.items():
        if count != factors[key]:
            raise ValueError(
                f"Megatron optimizer replica participant count differs for {key}"
            )
        covered[key] += sum(end - start for start, end in intervals)
    for named in component.table.named_d_tensors:
        key = named.global_tensor_id
        meta = named.d_tensor.global_tensor_meta
        if factors[key] > 1 and covered[key] != prod(meta.global_shape) * meta.itemsize:
            raise ValueError(
                f"Megatron optimizer replica participant count differs for {key}"
            )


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
    models = checkpoint_state["model"]
    if not isinstance(models, (list, tuple)):
        models = (models,)
    if not models:
        raise ValueError("Megatron model requires at least one model chunk")
    chunks = [_unwrap_model(model) for model in models]
    optimizer = checkpoint_state.get("optimizer")
    topology = _topology(ctx, chunks, optimizer)
    syncs = [
        cast(Callable[..., None], sync)
        if callable(sync := getattr(outer, "start_param_sync", None))
        and getattr(
            getattr(outer, "ddp_config", None), "use_distributed_optimizer", True
        )
        and getattr(
            getattr(outer, "ddp_config", None), "param_sync_via_bucket_group", True
        )
        else None
        for outer, _ in chunks
    ]
    return chunks, topology, syncs


def _sync_parameters(chunks, syncs):
    for (outer, _), sync in zip(chunks, syncs, strict=True):
        if sync is None:
            continue
        sync(force_sync=True)
        reset = getattr(outer, "reset_param_sync_dispatch_state", None)
        if callable(reset):
            reset()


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
        chunks, topology, syncs = local
        cells, expert_cells, group_reports = _stage_meshes(ctx, topology)
        flags = set().union(
            *gather(
                ctx,
                runtime._collective(
                    ctx,
                    lambda: _tie_flags(chunks),
                    label="Megatron tied embedding preparation",
                ),
            )
        )
        if len(flags) > 1:
            raise ValueError("ranks disagree on Megatron tied embeddings")
        tied = topology.pp_size > 1 and True in flags
        tensors, parameters, signature = runtime._collective(
            ctx,
            lambda: _model_tensors(chunks, topology, tied),
            label="Megatron model layout preparation",
        )
        all_meta = self.data_accessor is not None and all(
            tensor.device.type == "meta" for tensor in tensors.values()
        )
        sync_flags = tuple(sync is not None for sync in syncs)
        reports = gather(ctx, (*signature, sync_flags, all_meta))
        specs, owners, self.aliases, meshes = _agree_inventory(
            reports, cells, expert_cells, group_reports, topology, tied, ctx
        )
        shape_hints = {
            key: "padded vocabulary size changed; use the same padded vocabulary size across TP sizes"
            for key, spec in specs.items()
            if spec.vocab
        }
        if "optimizer" in checkpoint_state:
            self.optimizer = OptimizerState(
                checkpoint_state["optimizer"],
                parameters,
                specs,
                owners,
                shape_hints,
                topology,
                cells,
                ctx,
                gather,
                self.loading,
                data_accessor=self.data_accessor,
                expert_cells=expert_cells,
            )

        # Peers in a PP stage must enter the same DDP gathers. Only an all-meta
        # stage with external storage can skip them.
        stages_to_sync = {
            stage
            for (stage, _, _), rank in cells.items()
            if any(reports[rank][-2]) and not reports[rank][-1]
        }
        if stages_to_sync:
            runtime._collective(
                ctx,
                lambda: (
                    _sync_parameters(chunks, syncs)
                    if topology.pp_rank in stages_to_sync
                    else None
                ),
                label="Megatron parameter sync",
            )

        def describe(key, _value, _ctx, _mesh):
            stages = owners[key]
            return specs[key].layout(stages, meshes[stages])

        inventory = {
            key: tensors[key]
            if key in tensors
            else torch.empty(
                () if not spec.local_shape else (0,), dtype=spec.dtype, device="meta"
            )
            for key, spec in specs.items()
        }
        model_component = runtime._collective(
            ctx,
            lambda: runtime.build_component(
                "model",
                inventory,
                {"aliases": self.aliases, "_gdcp_megatron_model": 1},
                ctx,
                describe=describe,
                aliases=self.aliases,
                data_accessor=self.data_accessor,
                loading=self.loading,
                global_inventory=True,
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
    state = MegatronAdapter(data_accessor=data_accessor).describe(checkpoint_state, ctx)
    return state, None, None


def _verify_objects(state: CheckpointState, ctx: RankContext):
    digest = runtime._collective(
        ctx,
        lambda: sha256(
            runtime.desc.json_bytes(
                {component.name: component.objects for component in state.components}
            )
        ).digest(),
        label="Megatron component objects digest",
    )
    if any(other != digest for other in gather(ctx, digest)):
        raise ValueError("ranks disagree on Megatron checkpoint component objects")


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
        select_submesh_writers=_verify_objects,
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
