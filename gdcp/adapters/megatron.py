"""Megatron model tensors and Adam optimizer checkpoints."""

import base64
import enum
import io
import os
import pickle
import pickletools
import re
import struct
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib import import_module
from itertools import chain, product
from math import prod
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TypeVar, Any, cast

import torch
from gdtensor_conn._torch_dist import dist
from torch import Tensor, nn

from gdtensor.builder import (
    ComputeMesh,
    GlobalTensorMeta,
    NaiveDTensor,
    Replicate,
    Shard,
    StridedShard,
    global_tensor_meta_of,
)
from gdtensor_conn.coord import GlooCoordinator, NcclCoordinator

from ..checkpointer import _validate_unpadded_vocab_size
from ..state import CheckpointState, RankContext
from . import _megatron_optimizer as optim
from . import _torch_runtime as runtime
from ._megatron_optimizer import (
    OptimizerState,
    ReplicatedMegatronOptimizerAccessor,
    StreamingMegatronOptimizerAccessor,
)
from .torch_access import ReplicaSnapshots, TorchAccessor, _local_tensor
from .access_checks import owned_digest, owned_digests_batched

_DEFAULT_OWNED_DIGEST = owned_digest


_ABSENT = object()
_EMBEDDING = "embedding.word_embeddings.weight"
_OUTPUT = "output_layer.weight"
_VOCAB_SLOTS = {_EMBEDDING, _OUTPUT, "output_layer.bias"}
_TE_EXTRA = "te_extra_state"
_EXTRA_SUFFIX = re.compile(r"^_extra_state\d*$")
_QUANTIZED_PARAMETERS = {
    "QuantizedTensor",
    "Float8Tensor",
    "MXFP8Tensor",
    "NVFP4Tensor",
    "GroupedTensor",
}
_SAFE_TE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("builtins", "bool"),
        ("builtins", "bytearray"),
        ("builtins", "bytes"),
        ("builtins", "complex"),
        ("builtins", "dict"),
        ("builtins", "float"),
        ("builtins", "frozenset"),
        ("builtins", "int"),
        ("builtins", "list"),
        ("builtins", "object"),
        ("builtins", "range"),
        ("builtins", "set"),
        ("builtins", "slice"),
        ("builtins", "str"),
        ("builtins", "tuple"),
        ("collections", "OrderedDict"),
        ("collections", "deque"),
        ("copyreg", "_reconstructor"),
        ("_codecs", "encode"),
        ("torch", "Size"),
        ("torch", "FloatStorage"),
        ("torch", "DoubleStorage"),
        ("torch", "HalfStorage"),
        ("torch", "BFloat16Storage"),
        ("torch", "ByteStorage"),
        ("torch", "CharStorage"),
        ("torch", "ShortStorage"),
        ("torch", "IntStorage"),
        ("torch", "LongStorage"),
        ("torch", "BoolStorage"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_tensor"),
        ("torch._tensor", "_rebuild_from_type_v2"),
        ("torch.storage", "UntypedStorage"),
        ("torch.storage", "_load_from_bytes"),
        ("megatron.core.safe_globals", "safe_load_from_bytes"),
        ("megatron.core.extensions.transformer_engine", "TEDelayedScaling"),
        ("transformer_engine.common.recipe", "DelayedScaling"),
        ("transformer_engine.common.recipe", "Float8CurrentScaling"),
        ("transformer_engine.common.recipe", "Float8BlockScaling"),
        ("transformer_engine.common.recipe", "MXFP8BlockScaling"),
        ("transformer_engine.common.recipe", "NVFP4BlockScaling"),
        ("transformer_engine.common.recipe", "CustomRecipe"),
        ("transformer_engine.common.recipe", "Format"),
        ("transformer_engine.common.recipe", "_FormatHelper"),
        ("transformer_engine.common.recipe", "MMParams"),
        ("transformer_engine.common.recipe", "QParams"),
        ("transformer_engine.common.recipe", "Recipe"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.dtypes", "Float32DType"),
        ("numpy.dtypes", "Float64DType"),
        ("numpy.dtypes", "Int32DType"),
        ("numpy.dtypes", "Int64DType"),
        ("numpy.dtypes", "UInt8DType"),
        ("numpy.dtypes", "UInt32DType"),
        ("numpy.dtypes", "BoolDType"),
    }
)
_UNSUPPORTED_PACKED_MODULES = {"MambaMixer", "GatedDeltaNet", "GatedDeltaProduct"}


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
    vocab_padded_rows: int | None = None

    def layout(
        self,
        owners,
        mesh,
        *,
        optimizer=False,
        replica_count=None,
        distributed=True,
        dtype=None,
    ):
        placement = (
            Shard(0) if optimizer and distributed and self.local_shape else Replicate()
        )
        axes: list[Replicate | Shard | StridedShard] = [self.tp, placement]
        if (len(owners) if replica_count is None else replica_count) > 1:
            axes.insert(0, Replicate())
        if dtype is None:
            dtype = torch.float32 if optimizer else self.dtype
        return NaiveDTensor(
            GlobalTensorMeta(self.shape, runtime._DTYPES[dtype], dtype.itemsize),
            axes,
            mesh,
        )


T = TypeVar("T")


def gather(ctx: RankContext, value: T) -> list[T]:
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
        dist.all_gather_object(reports, value, group=coordinator.group)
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
    for name, collection in product(names, collections):
        group = getattr(collection, name, None)
        if group is not None:
            yield group
    for name, source in product(names, sources):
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
    members = (
        (global_rank,) if group is None else tuple(dist.get_process_group_ranks(group))
    )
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
        if any(dist.get_world_size(g) > 1 for g in all_groups) or any(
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
    if dp_cp is None and (
        groups["cp"] is None or dist.get_world_size(groups["cp"]) == 1
    ):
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
        if any(
            _group_members(group, ctx.global_rank) != members[axis]
            for group in _iter_groups(axis, sources, collections)
        ):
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
    if getattr(parameter, "partition_sizes", None) is not None:
        raise NotImplementedError(
            f"{name}: Megatron parameters with partition_sizes are not supported"
        )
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
    if (
        getattr(config, "softmax_type", "vanilla") != "vanilla"
        or getattr(module, "softmax_type", "vanilla") != "vanilla"
    ):
        raise NotImplementedError("Megatron attention requires vanilla softmax_type")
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
        if field == "bias" and not _has_parameter(param):
            continue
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


def _has_parameter(value):
    return isinstance(value, nn.Parameter) and value.numel() > 0


def _grouped_linears(path, experts, config, indices, gated):
    configs = (config, getattr(experts, "config", None))
    if any(
        getattr(cfg, "moe_use_grouped_tensor", False)
        or getattr(cfg, "moe_mlp_glu_interleave_size", None) is not None
        or getattr(cfg, "use_transformer_engine_op_fuser", False)
        for cfg in configs
    ) or getattr(experts, "_with_fused_impl", False):
        raise NotImplementedError(
            f"{path}: unsupported TEGroupedMLP grouped tensor, GLU interleave or op fuser"
        )
    if len(indices) != getattr(experts, "num_local_experts", None):
        raise ValueError(f"{path}: invalid TEGroupedMLP num_local_experts")
    linears = {}
    for field in ("linear_fc1", "linear_fc2"):
        fc = getattr(experts, field, None)
        if not isinstance(fc, nn.Module):
            raise ValueError(f"{path}: TEGroupedMLP is missing {field}")
        if any(
            getattr(source, option, False)
            for source in (fc, *configs)
            for option in ("moe_single_grouped_weight", "moe_single_grouped_bias")
        ):
            raise NotImplementedError(
                f"{path}.{field}: TEGroupedMLP requires separate expert weights and biases"
            )
        if getattr(fc, "num_gemms", None) != len(indices):
            raise ValueError(f"{path}.{field}: invalid TEGroupedMLP num_gemms")
        params = dict(fc.named_parameters(recurse=False))
        weights = {f"weight{i}" for i in range(len(indices))}
        biases = {f"bias{i}" for i in range(len(indices))}
        found_biases = {name for name in params if name.startswith("bias")}
        if (
            params.keys() != weights | found_biases
            or (found_biases and found_biases != biases)
            or not all(_has_parameter(p) for p in params.values())
        ):
            raise ValueError(
                f"{path}.{field}: invalid TEGroupedMLP weight or bias slots"
            )
        if field == "linear_fc1" and any(
            getattr(cfg, "gated_linear_unit", False) for cfg in configs
        ):
            gated.update(map(id, params.values()))
        linears[field] = fc
    return linears


def _check_module_support(path, module, config):
    if type(module).__name__ in _UNSUPPORTED_PACKED_MODULES:
        raise NotImplementedError(
            f"{path}: Megatron {type(module).__name__} is not supported"
        )
    if getattr(module, "in_proj_split_sections", None) is not None:
        raise NotImplementedError(
            f"{path}: Megatron split-section projections are not supported"
        )
    if getattr(module, "linear_qkv_down_proj", None) is not None:
        raise NotImplementedError(
            f"{path}: Megatron fused MLA linear_qkv_down_proj is not supported"
        )
    if getattr(config, "fp8_param_gather", False) or getattr(
        getattr(module, "ddp_config", None), "fp8_param_gather", False
    ):
        raise NotImplementedError("Megatron fp8_param_gather is not supported")
    if getattr(config, "use_transformer_engine_op_fuser", False) or getattr(
        module, "_with_fused_impl", False
    ):
        raise NotImplementedError(
            "Megatron TransformerEngine op fuser is not supported"
        )
    if getattr(config, "hierarchical_context_parallel_sizes", None):
        raise NotImplementedError(
            "Megatron hierarchical context parallelism is not supported"
        )
    if (
        getattr(config, "gtp_weight_remat_size", None)
        or getattr(config, "gtp_remat_size", None)
        or 1
    ) > 1:
        raise NotImplementedError("Megatron GTP rematerialization is not supported")
    if (
        getattr(config, "expert_gtp_weight_remat_size", None)
        or getattr(config, "expert_gtp_remat_size", None)
        or 1
    ) > 1:
        raise NotImplementedError(
            "Megatron expert GTP rematerialization is not supported"
        )
    if getattr(config, "moe_latent_size", None):
        raise NotImplementedError("Megatron MoE latent projections are not supported")
    if (
        getattr(config, "mtp_num_layers", None)
        or getattr(module, "mtp_num_layers", None)
        or getattr(module, "mtp_process", False)
    ):
        raise NotImplementedError("Megatron MTP is not supported")


def _moe_layer_entry(path, module, config, gated):
    expert_module = getattr(module, "experts", None)
    kind = type(expert_module).__name__
    if kind not in ("SequentialMLP", "TEGroupedMLP"):
        raise NotImplementedError(
            f"{path}: Megatron MoE experts must use SequentialMLP or TEGroupedMLP, got {kind}"
        )
    local_experts = getattr(expert_module, "local_experts", None)
    try:
        indices = tuple(getattr(module, "local_expert_indices", ()))
    except TypeError as exc:
        raise ValueError(f"{path}: invalid Megatron local_expert_indices") from exc
    bad_sequential = kind == "SequentialMLP" and (
        not isinstance(local_experts, nn.ModuleList)
        or len(indices) != len(local_experts)
    )
    if (
        any(type(index) is not int or index < 0 for index in indices)
        or len(set(indices)) != len(indices)
        or bad_sequential
    ):
        raise ValueError(f"{path}: invalid Megatron local_expert_indices")
    if any(
        getattr(module, attr, None) is not None
        for attr in ("fc1_latent_proj", "fc2_latent_proj", "latent_proj")
    ):
        raise NotImplementedError("Megatron MoE latent projections are not supported")
    linears = (
        _grouped_linears(path, expert_module, config, indices, gated)
        if kind == "TEGroupedMLP"
        else {}
    )
    return indices, getattr(config, "num_moe_experts", None), linears


def _chunk_layout(model, tp_size):
    gated, vocab = set(), set()
    layers, experts = {}, {}
    for path, module in model.named_modules():
        config = getattr(module, "config", None)
        _check_module_support(path, module, config)
        if type(module).__name__ == "MoELayer" or (
            hasattr(module, "local_expert_indices") and hasattr(module, "experts")
        ):
            experts[path] = _moe_layer_entry(path, module, config, gated)
        _attention_layout(module, config, tp_size)
        fc1 = getattr(module, "linear_fc1", None)
        if fc1 is not None and getattr(config, "gated_linear_unit", False):
            gated.update(
                id(p)
                for p in (getattr(fc1, "weight", None), getattr(fc1, "bias", None))
                if _has_parameter(p)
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


def _extra_format(name, value):
    if value is None:
        return None
    if isinstance(value, io.BytesIO):
        return "bytesio" if value.getvalue() else None
    if (
        isinstance(value, Tensor)
        and value.dtype == torch.uint8
        and (value.ndim == 1 and value.is_contiguous())
    ):
        return "u8" if value.numel() else None
    raise NotImplementedError(
        f"{name}: TransformerEngine _extra_state carrier is not supported"
    )


def _extra_bytes(name, value, fmt):
    if fmt == "bytesio":
        return value.getvalue()
    if fmt == "u8":
        if value.device.type == "meta":
            raise ValueError(
                f"{name}: active TransformerEngine _extra_state must be concrete"
            )
        return value.detach().cpu().numpy().tobytes()
    return None


def _extra_grid(topology, domain):
    if domain == "expert":
        return (topology.etp_rank, topology.edp_rank), (
            topology.etp_size,
            topology.edp_size,
        )
    return (topology.tp_rank, topology.dp_cp_rank), (
        topology.tp_size,
        topology.dp_cp_size,
    )


def _is_te_module(module: nn.Module) -> bool:
    return any(
        base.__module__.startswith(
            ("transformer_engine.", "megatron.core.extensions.transformer_engine")
        )
        for base in type(module).__mro__
    )


def _supports_active_extra_state(module: nn.Module, *, grouped: bool) -> bool:
    setter_owner = next(
        (cls for cls in type(module).__mro__ if "set_extra_state" in cls.__dict__),
        nn.Module,
    )
    if setter_owner is nn.Module or setter_owner.__module__.startswith(
        "megatron.core.tensor_parallel."
    ):
        return False
    if grouped and not getattr(module, "_load_state_dict_pre_hooks", None):
        return False
    return True


def _safe_load_storage_from_bytes(data: bytes):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


class _SafeTEUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in _SAFE_TE_GLOBALS:
            raise pickle.UnpicklingError(
                f"disallowed TransformerEngine _extra_state global {module}.{name}"
            )
        if (module, name) in (
            ("torch.storage", "_load_from_bytes"),
            ("megatron.core.safe_globals", "safe_load_from_bytes"),
        ):
            return _safe_load_storage_from_bytes
        return super().find_class(module, name)


_SAFE_TE_PICKLE_MODULE = SimpleNamespace(
    Unpickler=_SafeTEUnpickler,
    UnpicklingError=pickle.UnpicklingError,
    load=lambda stream, **kw: _SafeTEUnpickler(stream, **kw).load(),
    loads=lambda data, **kw: _SafeTEUnpickler(io.BytesIO(data), **kw).load(),
)
_STRING_OPCODES = frozenset(
    {
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
        "UNICODE",
        "BINUNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE8",
    }
)


def _check_te_global(name: str, mod: str, attr: str) -> None:
    if (mod, attr) not in _SAFE_TE_GLOBALS:
        raise ValueError(
            f"{name}: disallowed TransformerEngine _extra_state global {mod}.{attr}"
        )


def _step_te_pickle_op(name, op, arg, memo, recent, last_string, next_memo):
    if op in ("INST", "EXT1", "EXT2", "EXT4"):
        raise ValueError(
            f"{name}: unsupported pickle opcode {op} in TransformerEngine _extra_state"
        )
    if op == "GLOBAL":
        if not isinstance(arg, str) or " " not in arg:
            raise ValueError(
                f"{name}: invalid GLOBAL reference in TransformerEngine _extra_state"
            )
        _check_te_global(name, *arg.split(" ", 1))
        recent.clear()
        return None, next_memo
    if op == "STACK_GLOBAL":
        if len(recent) < 2:
            raise ValueError(
                f"{name}: invalid STACK_GLOBAL in TransformerEngine _extra_state"
            )
        attr, mod = recent.pop(), recent.pop()
        _check_te_global(name, mod, attr)
        recent.clear()
        return None, next_memo
    if op in _STRING_OPCODES:
        if isinstance(arg, str):
            recent.append(arg)
            return arg, next_memo
        recent.clear()
        return None, next_memo
    if op in ("PUT", "BINPUT", "LONG_BINPUT"):
        if isinstance(arg, int):
            memo[arg] = last_string
        return last_string, next_memo
    if op == "MEMOIZE":
        memo[next_memo] = last_string
        return last_string, next_memo + 1
    if op in ("GET", "BINGET", "LONG_BINGET"):
        val = memo.get(arg) if isinstance(arg, int) else None
        if val is not None:
            recent.append(val)
            return val, next_memo
    recent.clear()
    return None, next_memo


def _validate_te_pickle_stream(name: str, raw: bytes) -> None:
    stop_pos: int | None = None
    next_memo = 0
    memo: dict[int, str | None] = {}
    recent: list[str] = []
    last_string: str | None = None
    try:
        ops = list(pickletools.genops(raw))
    except Exception as exc:
        raise ValueError(
            f"{name}: malformed TransformerEngine _extra_state payload"
        ) from exc
    for opcode, arg, pos in ops:
        if opcode.name == "STOP":
            stop_pos = pos
            break
        last_string, next_memo = _step_te_pickle_op(
            name, opcode.name, arg, memo, recent, last_string, next_memo
        )
    if stop_pos is None or stop_pos + 1 != len(raw):
        raise ValueError(
            f"{name}: truncated or trailing TransformerEngine _extra_state payload"
        )


def _read_te_zip_pickles(name: str, stream: io.BytesIO) -> list[bytes]:
    with zipfile.ZipFile(stream) as archive:
        pkl_names = [item for item in archive.namelist() if item.endswith(".pkl")]
        if not any(item.endswith("data.pkl") for item in pkl_names):
            raise ValueError(f"{name}: malformed TransformerEngine BytesIO archive")
        return [archive.read(member) for member in pkl_names]


def _validate_te_zip_archive(name: str, stream: io.BytesIO) -> None:
    try:
        members = _read_te_zip_pickles(name, stream)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"{name}: malformed TransformerEngine BytesIO archive"
        ) from exc
    for payload in members:
        _validate_te_pickle_stream(name, payload)


def _decode_te_extra_state(name: str, fmt: str, raw: bytes) -> Any:
    if fmt == "u8":
        _validate_te_pickle_stream(name, raw)
        try:
            return _SafeTEUnpickler(io.BytesIO(raw)).load()
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
    stream = io.BytesIO(raw)
    if zipfile.is_zipfile(stream):
        stream.seek(0)
        _validate_te_zip_archive(name, stream)
        try:
            return torch.load(
                io.BytesIO(raw),
                map_location="cpu",
                weights_only=False,
                pickle_module=_SAFE_TE_PICKLE_MODULE,
            )
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
    _validate_te_pickle_stream(name, raw)
    try:
        return _SafeTEUnpickler(io.BytesIO(raw)).load()
    except Exception as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _validate_te_decoded_state(name: str, decoded: Any) -> None:
    if not isinstance(decoded, dict) or not isinstance(
        decoded.get("extra_fp8_variables"), dict
    ):
        raise ValueError(f"{name}: malformed TransformerEngine _extra_state structure")
    recipe = decoded.get("recipe")
    if recipe is None or type(recipe).__name__ not in (
        "DelayedScaling",
        "TEDelayedScaling",
    ):
        return
    history_len = getattr(recipe, "amax_history_len", None)
    if type(history_len) is not int or history_len <= 0:
        raise ValueError(
            f"{name}: invalid TransformerEngine DelayedScaling history length"
        )
    for field in ("scale_fwd", "amax_history_fwd", "scale_bwd", "amax_history_bwd"):
        tensor = decoded.get(field)
        if not isinstance(tensor, Tensor) or tensor.numel() == 0:
            raise ValueError(
                f"{name}: missing or empty TransformerEngine _extra_state field {field}"
            )
    if (
        decoded["amax_history_fwd"].numel() % history_len
        or decoded["amax_history_bwd"].numel() % history_len
    ):
        raise ValueError(
            f"{name}: TransformerEngine _extra_state history shape disagrees with amax_history_len"
        )


def _validate_grouped_te_decoded(
    name: str, module: nn.Module, states: list[Any]
) -> None:
    recipes = [state.get("recipe") for state in states]
    if any(r is not None for r in recipes) and any(r is None for r in recipes):
        raise ValueError(f"{name}: inconsistent TEGroupedLinear _extra_state recipes")
    first = recipes[0]
    if first is None or type(first).__name__ not in (
        "DelayedScaling",
        "TEDelayedScaling",
    ):
        return
    history_len = getattr(first, "amax_history_len", None)
    if type(history_len) is not int or history_len <= 0:
        raise ValueError(
            f"{name}: invalid TEGroupedLinear DelayedScaling history length"
        )
    if any(getattr(r, "amax_history_len", None) != history_len for r in recipes):
        raise ValueError(f"{name}: inconsistent TEGroupedLinear amax_history_len")
    for field in ("scale_fwd", "amax_history_fwd", "scale_bwd", "amax_history_bwd"):
        sizes = {state[field].numel() for state in states}
        if len(sizes) > 1:
            raise ValueError(
                f"{name}: inconsistent TEGroupedLinear _extra_state {field} shapes"
            )
    for field in ("amax_history_fwd", "amax_history_bwd"):
        total = sum(state[field].numel() for state in states)
        if total % history_len:
            raise ValueError(
                f"{name}: TEGroupedLinear {field} size is not divisible by amax_history_len"
            )


def _validate_te_extra_payload(name: str, fmt: str, raw: bytes) -> Any:
    decoded = _decode_te_extra_state(name, fmt, raw)
    _validate_te_decoded_state(name, decoded)
    return decoded


def _apply_grouped_extra(
    module: nn.Module, name: str, payload: dict[str, Tensor | io.BytesIO]
) -> None:
    incompatible = module.load_state_dict(payload, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"{name}: target TEGroupedLinear did not consume extra state keys "
            f"{sorted(incompatible.unexpected_keys)}"
        )


def _hash_bytes(digest, tag: bytes, data: bytes) -> None:
    digest.update(tag)
    digest.update(len(data).to_bytes(8, "little"))
    digest.update(data)


def _hash_te_value(digest, value):
    if value is None:
        digest.update(b"N")
    elif type(value) is bool:
        digest.update(b"B1" if value else b"B0")
    elif isinstance(value, int):
        _hash_bytes(digest, b"I", str(value).encode("ascii"))
    elif isinstance(value, float):
        digest.update(b"F")
        digest.update(struct.pack("<d", value))
    elif isinstance(value, str):
        _hash_bytes(digest, b"S", value.encode("utf-8"))
    elif isinstance(value, (bytes, bytearray)):
        _hash_bytes(digest, b"Y", bytes(value))
    elif isinstance(value, Tensor):
        cpu = value.detach().cpu().contiguous()
        _hash_bytes(digest, b"T", str(cpu.dtype).encode("ascii"))
        digest.update(len(cpu.shape).to_bytes(8, "little"))
        for dim in cpu.shape:
            digest.update(dim.to_bytes(8, "little"))
        _hash_bytes(digest, b"t", cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, enum.Enum):
        label = f"{type(value).__module__}.{type(value).__qualname__}.{value.name}"
        _hash_bytes(digest, b"E", label.encode("utf-8"))
    elif isinstance(value, type):
        label = f"{value.__module__}.{value.__qualname__}"
        _hash_bytes(digest, b"C", label.encode("utf-8"))
    elif isinstance(value, dict):
        digest.update(b"D")
        digest.update(len(value).to_bytes(8, "little"))
        for key in sorted(
            value, key=lambda item: (type(item).__qualname__, repr(item))
        ):
            _hash_te_value(digest, key)
            _hash_te_value(digest, value[key])
        digest.update(b"d")
    elif isinstance(value, (list, tuple)):
        digest.update(b"L" if isinstance(value, list) else b"P")
        digest.update(len(value).to_bytes(8, "little"))
        for item in value:
            _hash_te_value(digest, item)
        digest.update(b"l" if isinstance(value, list) else b"p")
    elif hasattr(value, "__dict__"):
        label = f"{type(value).__module__}.{type(value).__qualname__}"
        _hash_bytes(digest, b"O", label.encode("utf-8"))
        _hash_te_value(digest, value.__dict__)
    else:
        label = f"{type(value).__module__}.{type(value).__qualname__}:{value!r}"
        _hash_bytes(digest, b"V", label.encode("utf-8"))


def _extra_digest(module: nn.Module, name: str, fmt: str, raw: bytes) -> bytes:
    if _is_te_module(module):
        decoded = _validate_te_extra_payload(name, fmt, raw)
        digest = sha256()
        _hash_bytes(digest, b"M", fmt.encode("ascii"))
        _hash_te_value(digest, decoded)
        return digest.digest()
    return sha256(raw).digest()


def _record_extra(
    entries,
    local_raw,
    bindings,
    module,
    keys,
    domain,
    value,
    topology,
    loading,
    *,
    grouped=False,
):
    fmt = _extra_format(keys[0], value)
    if grouped and fmt is not None and not loading:
        if fmt == "u8" and value.device.type == "meta":
            raise ValueError(
                f"{keys[0]}: active TransformerEngine _extra_state must be concrete"
            )
        split = getattr(module, "_split_extra_state", None)
        if not callable(split):
            raise NotImplementedError(
                f"{keys[0]}: TEGroupedLinear requires _split_extra_state"
            )
        values = split(io.BytesIO(value.getvalue()) if fmt == "bytesio" else value)
        if not isinstance(values, (tuple, list)) or len(values) != len(keys):
            raise ValueError(f"{keys[0]}: invalid TEGroupedLinear _extra_state split")
    else:
        values = [value] * len(keys)
    if (
        grouped
        and fmt is not None
        and any(_extra_format(keys[0], part) is None for part in values)
    ):
        raise ValueError(f"{keys[0]}: incomplete TEGroupedLinear _extra_state split")
    coords, grid = _extra_grid(topology, domain)
    for name, part in zip(keys, values, strict=True):
        if name in entries:
            raise ValueError(f"{name}: duplicate TransformerEngine _extra_state owner")
        carrier = _extra_format(name, part)
        raw = None if loading else _extra_bytes(name, part, carrier)
        digest = (
            _extra_digest(module, name, carrier, raw)
            if raw is not None and carrier is not None
            else None
        )
        if raw is not None:
            local_raw[name] = raw
        entries[name] = (domain, coords, grid, carrier, digest)
    bindings.append((module, keys, grouped, coords))


def _merge_extra_report(rank, report, topology, entries, owners, writers, loading):
    for name, (domain, coords, grid, fmt, digest) in report.items():
        owner = (topology.pp_rank, topology.ep_rank if domain == "expert" else None)
        if (
            owners.setdefault(name, (domain, grid, owner)) != (domain, grid, owner)
            or coords in entries[name]
        ):
            raise ValueError(
                f"{name}: conflicting TransformerEngine _extra_state owners"
            )
        entries[name][coords] = (fmt, digest)
        if not loading and digest is not None:
            writers.setdefault((name, digest), rank)


def _agree_extra(reports, topologies, *, loading):
    entries = defaultdict(dict)
    owners = {}
    writers: dict[tuple[str, bytes], int] = {}
    for rank, (report, topology) in enumerate(zip(reports, topologies, strict=True)):
        _merge_extra_report(rank, report, topology, entries, owners, writers, loading)
    for name, replicas in entries.items():
        _, grid, _ = owners[name]
        if len(replicas) != prod(grid):
            raise ValueError(
                f"{name}: incomplete TransformerEngine _extra_state replica grid"
            )
        if not loading and len({fmt is None for fmt, _ in replicas.values()}) > 1:
            raise ValueError(
                f"{name}: empty and active TransformerEngine _extra_state replicas disagree"
            )
    return entries, owners, writers


def _encode_extra_objects(entries, owners, payloads):
    def payload(name, fmt, digest):
        return {
            "fmt": fmt,
            "b64": base64.b64encode(payloads[name, digest]).decode("ascii"),
        }

    objects = {}
    for name, replicas in sorted(entries.items()):
        fmt, digest = next(iter(replicas.values()))
        if fmt is None:
            continue
        domain, grid, _ = owners[name]
        if all(value == (fmt, digest) for value in replicas.values()):
            objects[name] = {
                "mode": "replicated",
                "domain": domain,
                **payload(name, fmt, digest),
            }
        else:
            objects[name] = {
                "mode": "per_replica",
                "domain": domain,
                "grid": list(grid),
                "entries": {
                    f"{t},{d}": payload(name, *replicas[t, d])
                    for t, d in sorted(replicas)
                },
            }
    return objects


def _decode_extra_payload(name, entry):
    if (
        not isinstance(entry, dict)
        or entry.keys() != {"fmt", "b64"}
        or entry["fmt"] not in ("u8", "bytesio")
        or not isinstance(entry["b64"], str)
        or not entry["b64"]
    ):
        raise ValueError(f"{name}: invalid TransformerEngine _extra_state payload")
    try:
        raw = base64.b64decode(entry["b64"], validate=True)
    except ValueError as exc:
        raise ValueError(
            f"{name}: invalid TransformerEngine _extra_state base64"
        ) from exc
    if not raw:
        raise ValueError(f"{name}: empty TransformerEngine _extra_state payload")
    return entry["fmt"], raw


def _build_pending_extra(module, keys, grouped, coords, decoded):
    if not any(name in decoded for name in keys):
        return None
    if not all(name in decoded for name in keys):
        raise ValueError(f"{keys[0]}: incomplete TEGroupedLinear _extra_state slots")
    if not _supports_active_extra_state(module, grouped=grouped):
        raise ValueError(
            f"{keys[0]}: target module has no TransformerEngine _extra_state setter"
        )
    validate_pickle = _is_te_module(module)
    values: list[Tensor | io.BytesIO] = []
    decoded_states: list[Any] = []
    for name in keys:
        replicas = decoded[name]
        fmt, raw = replicas[None if None in replicas else coords]
        if validate_pickle:
            decoded_states.append(_validate_te_extra_payload(name, fmt, raw))
        values.append(
            torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
            if fmt == "u8"
            else io.BytesIO(raw)
        )
    if grouped and validate_pickle:
        _validate_grouped_te_decoded(keys[0], module, decoded_states)
    if grouped:
        payload = {
            "_extra_state" if i == 0 else f"_extra_state{i}": value
            for i, value in enumerate(values)
        }
        return partial(_apply_grouped_extra, module, keys[0]), payload
    return module.set_extra_state, values[0]


def _decode_extra_entry(name, entry, entries, domain, grid):
    if not isinstance(entry, dict) or entry.get("domain") != domain:
        raise ValueError(f"{name}: invalid TransformerEngine _extra_state domain")
    if entry.get("mode") == "replicated" and entry.keys() == {
        "mode",
        "domain",
        "fmt",
        "b64",
    }:
        return {
            None: _decode_extra_payload(
                name, {key: entry[key] for key in ("fmt", "b64")}
            )
        }
    if entry.get("mode") == "per_replica" and entry.keys() == {
        "mode",
        "domain",
        "grid",
        "entries",
    }:
        shape = entry["grid"]
        if (
            not isinstance(shape, list)
            or any(type(size) is not int for size in shape)
            or shape != list(grid)
        ):
            raise ValueError(
                f"{name}: TransformerEngine _extra_state replica grid differs from target {grid}"
            )
        coords = {f"{t},{d}": (t, d) for t, d in entries[name]}
        replicas = entry["entries"]
        if not isinstance(replicas, dict) or replicas.keys() != coords.keys():
            raise ValueError(
                f"{name}: invalid TransformerEngine _extra_state replica entries"
            )
        return {
            coord: _decode_extra_payload(name, replicas[key])
            for key, coord in coords.items()
        }
    raise ValueError(f"{name}: invalid TransformerEngine _extra_state mode")


def _prepare_extra_restore(saved, entries, owners, bindings):
    if not isinstance(saved, dict):
        raise ValueError("invalid TransformerEngine te_extra_state metadata")
    for name, replicas in entries.items():
        if name not in saved and any(fmt is not None for fmt, _ in replicas.values()):
            raise ValueError(
                f"{name}: active target TransformerEngine _extra_state is missing from checkpoint"
            )
    decoded: dict[str, dict[Any, tuple[str, bytes]]] = {}
    for name, entry in saved.items():
        if name not in owners:
            raise ValueError(
                f"{name}: saved TransformerEngine _extra_state has no target owner"
            )
        domain, grid, _ = owners[name]
        decoded[name] = _decode_extra_entry(name, entry, entries, domain, grid)
    pending: list[tuple[Callable[[Any], Any], Any]] = []
    for module, keys, grouped, coords in bindings:
        item = _build_pending_extra(module, keys, grouped, coords, decoded)
        if item is not None:
            pending.append(item)
    return pending


def _check_unquantized_tensor(raw, tensor):
    if type(tensor) not in (Tensor, nn.Parameter) or any(
        base.__name__ in _QUANTIZED_PARAMETERS for base in type(tensor).__mro__
    ):
        raise NotImplementedError(
            f"{raw}: unsupported Megatron tensor type {type(tensor).__name__}; quantized parameters are unsupported"
        )


def _route_grouped_linear(
    root,
    canonical_root,
    field,
    fc,
    indices,
    raw_parameters,
    values,
    routed,
    grouped_extra,
    entries,
    local_raw,
    bindings,
    topology,
    loading,
):
    linear_path = root.removesuffix(".local_experts") + f".{field}"
    keys = []
    for i, index in enumerate(indices):
        expert_path = f"{canonical_root}.{index}.{field}"
        keys.append(f"{expert_path}._extra_state")
        routed.update(
            (f"{linear_path}.{slot}{i}", f"{expert_path}.{slot}")
            for slot in ("weight", "bias")
            if f"{linear_path}.{slot}{i}" in raw_parameters
        )
    extra = f"{linear_path}._extra_state"
    if keys and extra in values:
        _record_extra(
            entries,
            local_raw,
            bindings,
            fc,
            keys,
            "expert",
            values[extra],
            topology,
            loading,
            grouped=True,
        )
        grouped_extra.add(extra)


def _route_chunk_experts(
    experts,
    layers,
    raw_parameters,
    values,
    expert_indices,
    entries,
    local_raw,
    bindings,
    topology,
    loading,
):
    prefixes, routed, grouped_extra = {}, {}, set()
    for path, (indices, total, linears) in experts.items():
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
        for field, fc in linears.items():
            _route_grouped_linear(
                root,
                canonical_root,
                field,
                fc,
                indices,
                raw_parameters,
                values,
                routed,
                grouped_extra,
                entries,
                local_raw,
                bindings,
                topology,
                loading,
            )
    routed.update(
        (raw, name)
        for raw in values
        if (name := _expert_key(raw, prefixes)) is not None
    )
    return routed, grouped_extra


def _index_chunk_parameters(
    raw_parameters, names, routed, vocab, domains, canonical, unpadded_vocab_size
):
    for raw, parameter in raw_parameters.items():
        if not getattr(parameter, "allreduce", True) and raw not in routed:
            raise NotImplementedError(
                f"{raw}: allreduce=False requires a SequentialMLP expert or a TEGroupedMLP expert"
            )
        if raw not in names:
            continue
        domain = "expert" if raw in routed else "dense"
        if domains.setdefault(id(parameter), domain) != domain:
            raise ValueError(
                f"{raw}: Megatron parameter alias crosses dense and expert owners"
            )
        canonical.setdefault(id(parameter), names[raw])
    if unpadded_vocab_size is None:
        return {}
    vocab_slots = {}
    for raw, parameter in raw_parameters.items():
        if raw not in names:
            continue
        if id(parameter) in vocab and raw not in _VOCAB_SLOTS:
            raise NotImplementedError(
                f"{raw}: unsupported VocabParallelEmbedding slot for unpadded_vocab_size"
            )
        if raw in _VOCAB_SLOTS:
            vocab_slots[canonical[id(parameter)]] = raw
    return vocab_slots


def _vocab_spec_rows(
    name, raw, tensor, placement, routed, topology, vocab_slots, unpadded_vocab_size
):
    if name not in vocab_slots:
        return None
    slot = vocab_slots[name]
    valid_dim = tensor.ndim == 1 if slot.endswith(".bias") else tensor.ndim >= 2
    vocab_tp = placement == Shard(0) or (
        type(placement) is Replicate and topology.tp_size == 1
    )
    if raw in routed or not vocab_tp or not valid_dim:
        raise ValueError(
            f"{name}: unpadded_vocab_size requires a dense vocabulary tensor "
            "with stride-1 row sharding and the expected weight or bias rank"
        )
    padded_rows = tensor.shape[0]
    if unpadded_vocab_size > padded_rows * topology.tp_size:
        raise ValueError(
            f"{name}: unpadded_vocab_size={unpadded_vocab_size} exceeds "
            f"padded vocabulary size {padded_rows * topology.tp_size}"
        )
    return padded_rows


def _record_chunk_value(
    raw,
    tensor,
    model,
    names,
    routed,
    grouped_extra,
    raw_parameters,
    gated,
    vocab,
    vocab_slots,
    canonical,
    origins,
    aliases,
    parameters,
    tensors,
    specs,
    embedding_keys,
    entries,
    local_raw,
    bindings,
    topology,
    loading,
    unpadded_vocab_size,
):
    suffix = raw.rsplit(".", 1)[-1]
    if _EXTRA_SUFFIX.match(suffix):
        if suffix != "_extra_state":
            raise NotImplementedError(
                f"{raw}: numbered _extra_state entries are not supported in model state_dict"
            )
        if raw not in grouped_extra:
            module = model.get_submodule(raw.rpartition(".")[0])
            domain = "expert" if raw in routed else "dense"
            _record_extra(
                entries,
                local_raw,
                bindings,
                module,
                [names[raw]],
                domain,
                tensor,
                topology,
                loading,
            )
        return
    if not isinstance(tensor, Tensor):
        raise NotImplementedError(f"{raw}: non-tensor Megatron model state")
    _check_unquantized_tensor(raw, tensor)
    name = names[raw]
    parameter = raw_parameters.get(raw)
    if raw in (_EMBEDDING, _OUTPUT) and parameter is not None:
        embedding_keys.add(raw)
    if name in origins:
        if parameter is not None and origins[name] is parameter:
            return
        raise ValueError(f"{name}: duplicate Megatron canonical key within PP stage")
    origins[name] = parameter
    if parameter is not None:
        first = canonical[id(parameter)]
        if first != name:
            aliases[name] = first
            return
        parameters[name] = parameter
    tensors[name] = tensor
    shape, placement = _parameter_layout(
        name,
        tensor,
        parameter,
        gated,
        topology.etp_size if raw in routed else topology.tp_size,
    )
    padded_rows = _vocab_spec_rows(
        name, raw, tensor, placement, routed, topology, vocab_slots, unpadded_vocab_size
    )
    if padded_rows is not None:
        shape[0] = unpadded_vocab_size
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
        padded_rows,
    )


def _model_tensors(chunks, topology, tied, loading=False, unpadded_vocab_size=None):
    tensors: dict[str, Tensor] = {}
    parameters: dict[str, nn.Parameter] = {}
    canonical, domains = {}, {}
    aliases, specs, origins = {}, {}, {}
    layer_indices, embedding_keys = [], set()
    chunk_signatures, expert_signatures, expert_indices = [], [], {}
    entries, local_raw, bindings = {}, {}, []
    for wrapper, model in chunks:
        if getattr(getattr(wrapper, "ddp_config", None), "fp8_param_gather", False):
            raise NotImplementedError("Megatron fp8_param_gather is not supported")
        gated, vocab, layers, experts = _chunk_layout(model, topology.tp_size)
        layer_indices.extend(index for _, index in layers.values())
        raw_parameters = dict(model.named_parameters(remove_duplicate=False))
        for raw, parameter in raw_parameters.items():
            _check_unquantized_tensor(raw, parameter)
        values = model.state_dict()
        routed, grouped_extra = _route_chunk_experts(
            experts,
            layers,
            raw_parameters,
            values,
            expert_indices,
            entries,
            local_raw,
            bindings,
            topology,
            loading,
        )
        names = {
            raw: routed.get(raw) or _canonical_key(raw, layers, tied) for raw in values
        }
        vocab_slots = _index_chunk_parameters(
            raw_parameters,
            names,
            routed,
            vocab,
            domains,
            canonical,
            unpadded_vocab_size,
        )
        chunk_signatures.append(
            (
                tuple(layers.items()),
                tuple(
                    raw
                    for raw in values
                    if raw not in routed and raw not in grouped_extra
                ),
            )
        )
        expert_signatures.append(tuple(routed.items()))
        for raw, tensor in values.items():
            _record_chunk_value(
                raw,
                tensor,
                model,
                names,
                routed,
                grouped_extra,
                raw_parameters,
                gated,
                vocab,
                vocab_slots,
                canonical,
                origins,
                aliases,
                parameters,
                tensors,
                specs,
                embedding_keys,
                entries,
                local_raw,
                bindings,
                topology,
                loading,
                unpadded_vocab_size,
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
        entries,
        local_raw,
        bindings,
    )


def _agree_stage_dense(stage, last, tied, dense, specs, owners, aliases, layer_owners):
    local_specs, parameters, local_aliases, layers, embedding_keys, *_ = dense
    if tied:
        expected = {_EMBEDDING} if stage == 0 else {_OUTPUT} if stage == last else set()
        if expected != embedding_keys or (expected and _EMBEDDING not in parameters):
            raise ValueError(
                "Megatron tied embedding owners must be the first and last PP stages"
            )
    for index in layers:
        if index in layer_owners:
            raise ValueError(f"Megatron canonical layer {index} has multiple owners")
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


def _record_expert_specs(
    stage, ep, expert_specs, expert_aliases, specs, owners, aliases
):
    for name, spec in expert_specs:
        if name in specs or name in aliases:
            raise ValueError(f"{name}: duplicate Megatron canonical expert key")
        specs[name] = spec
        owners[name] = ((stage, ep),)
    for name, canonical in expert_aliases:
        if name in specs or name in aliases:
            raise ValueError(f"{name}: duplicate Megatron canonical expert alias")
        aliases[name] = canonical


def _agree_stage_experts(stage, reports, expert_grid, topology, specs, owners, aliases):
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
        _record_expert_specs(
            stage, ep, expert_specs, expert_aliases, specs, owners, aliases
        )
    if reference_paths is None:
        return
    for path, indices in coverage.items():
        total = reference_paths[path]
        if sorted(indices) != list(range(len(indices) if total is None else total)):
            raise ValueError(
                f"{path}: Megatron local_expert_indices must partition global experts"
            )


def _check_tied_embedding_groups(grid, group_reports, last):
    for (p, t, d), rank in grid.items():
        record = group_reports[rank]
        if record.embd_members is None:
            continue
        endpoints = {group_reports[grid[s, t, d]].global_rank for s in (0, last)}
        if p not in (0, last) or set(record.embd_members) != endpoints:
            raise ValueError("Megatron embedding group disagrees with the PP endpoints")


def _agree_inventory(reports, grid, expert_grid, group_reports, topology, tied, ctx):
    specs = {}
    owners: dict[str, tuple[int, ...] | tuple[tuple[int, int], ...]] = {}
    aliases = {}
    layer_owners = {}
    last = topology.pp_size - 1
    for stage in range(topology.pp_size):
        dense, _, syncs, *_ = reports[grid[stage, 0, 0]]
        if any(
            (reports[grid[stage, t, d]][0], reports[grid[stage, t, d]][2])
            != (dense, syncs)
            for t, d in product(range(topology.tp_size), range(topology.dp_cp_size))
        ):
            raise ValueError(
                "ranks disagree on the ordered Megatron model layout or DDP sync within a PP stage"
            )
        _agree_stage_dense(
            stage, last, tied, dense, specs, owners, aliases, layer_owners
        )
        _agree_stage_experts(
            stage, reports, expert_grid, topology, specs, owners, aliases
        )
    if set(layer_owners) != set(range(len(layer_owners))):
        raise ValueError(
            "Megatron canonical layer indices must be contiguous from zero"
        )
    if tied:
        _check_tied_embedding_groups(grid, group_reports, last)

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


def _replica_owner_key(ownership, key):
    replica_key_fn = getattr(ownership, "replica_key", None)
    if replica_key_fn is not None:
        nbytes, axes_key = replica_key_fn(key)
        return (key, nbytes, axes_key) if nbytes else None
    intervals = ownership[key]
    if not intervals:
        return None
    nbytes = sum(end - start for start, end in intervals)
    return (key, nbytes, intervals)


def _component_replicas(component):
    request = component.data_request
    assert request is not None
    for named in component.table.named_d_tensors:
        key = named.global_tensor_id
        owner_key = _replica_owner_key(request.ownership, key)
        if owner_key is not None and _replica_factor(runtime.naive_of(named)) > 1:
            yield component, key, owner_key, request.tensors[key]


def _snapshot_candidate(component, tensor):
    return (
        type(component.accessor) is TorchAccessor
        and component.source_accessor is component.accessor
        and tensor.device.type == "cuda"
    )


class _ModelReplicaGate:
    def __init__(self, component, candidates, ctx):
        self.component, self.candidates, self.ctx = component, candidates, ctx
        self.snapshots = ReplicaSnapshots(
            {key: owner[1] for _, key, owner, _ in candidates}
        )
        component.accessor.replica_snapshots = self.snapshots
        self.checked = False
        self.error = None

    def _report(self):
        self.component.accessor.finish()
        self.snapshots.release()
        report = {}
        for _, key, owner, tensor in self.candidates:
            self._finish_digest(key, tensor)
            report[owner] = (
                tuple(tensor.shape),
                tensor.dtype,
                self.snapshots.digests[key],
            )
        return report

    def _finish_digest(self, key, tensor):
        if key not in self.snapshots.digests:
            self.snapshots.capture(key, _local_tensor(tensor), writer=False)
            self.snapshots.release()

    def verify(self):
        # Both commit and abort enter this collective before the storage
        # session's first vote. Keep the original exception across Result APIs.
        if self.checked:
            self._raise_saved_error()
            return
        self.checked = True
        try:
            local = runtime._collective(
                self.ctx, self._report, label="Megatron replica digest"
            )
            counts = _compare_replica_reports(gather(self.ctx, local), "model")
            _check_accessor_replica_counts(self.component, counts)
        except BaseException as exc:
            self.error = exc
            raise

    def _raise_saved_error(self):
        if self.error is not None:
            raise self.error

    def close(self):
        self.component.accessor.replica_snapshots = None
        self.snapshots.close()


def _verify_replicas(components, ctx: RankContext, name: str, *, fuse=False):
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

    if fuse and ctx.coordinator is not None:
        component = next((c for c in components if c.name == name), None)
        eligible = (
            component is not None
            and type(component.accessor) is TorchAccessor
            and all(_snapshot_candidate(c, tensor) for c, _, _, tensor in candidates)
        )
        if ctx.coordinator.vote(eligible):
            return runtime._collective(
                ctx,
                lambda: _ModelReplicaGate(component, candidates, ctx),
                label="Megatron replica snapshots",
            )

    def report():
        if owned_digest is _DEFAULT_OWNED_DIGEST and len(candidates) > 1:
            digests = owned_digests_batched(
                (owner_key, component, key, owner_key[1])
                for component, key, owner_key, _ in candidates
            )
            return {
                owner_key: (tuple(tensor.shape), tensor.dtype, digests[owner_key])
                for _, _, owner_key, tensor in candidates
            }
        return {
            owner_key: (
                tuple(tensor.shape),
                tensor.dtype,
                owned_digest(component, key),
            )
            for component, key, owner_key, tensor in candidates
        }

    reports = gather(
        ctx, runtime._collective(ctx, report, label="Megatron replica digest")
    )
    counts = _compare_replica_reports(reports, name)
    if optimizer_component is not None:
        _check_accessor_replica_counts(optimizer_component, counts)


def _compare_replica_reports(reports, name):
    first = {}
    counts = Counter()
    for ownership, value in chain.from_iterable(record.items() for record in reports):
        counts[ownership] += 1
        if first.setdefault(ownership, value) != value:
            raise ValueError(f"Megatron {name} replica differs for {ownership[0]}")
    return counts


def _check_accessor_replica_counts(component, counts):
    factors = {
        named.global_tensor_id: _replica_factor(runtime.naive_of(named))
        for named in component.table.named_d_tensors
    }
    covered = Counter()
    for (key, nbytes, _), count in counts.items():
        if count != factors[key]:
            raise ValueError(
                f"Megatron {component.name} replica participant count differs for {key}"
            )
        covered[key] += nbytes
    for named in component.table.named_d_tensors:
        key = named.global_tensor_id
        meta = named.d_tensor.global_tensor_meta
        if factors[key] > 1 and covered[key] != prod(meta.global_shape) * meta.itemsize:
            raise ValueError(
                f"Megatron {component.name} replica participant count differs for {key}"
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


def _vocab_metadata(specs, rows):
    keys = sorted(
        key for key, spec in specs.items() if spec.vocab_padded_rows is not None
    )
    if not keys:
        raise ValueError("unpadded_vocab_size requires at least one vocabulary tensor")
    if len({specs[key].vocab_padded_rows for key in keys}) != 1:
        raise ValueError(
            "Megatron vocabulary tensors disagree on padded vocabulary size"
        )
    return {"unpadded_vocab_size": rows, "keys": keys}


def _local_vocab_rows(spec, tp_size):
    return (
        tp_size == 1
        or spec.shape[0] == 1
        or (spec.vocab_padded_rows == -(-spec.shape[0] // tp_size))
    )


def _flat_slice(tensor, start, count):
    if tensor.is_contiguous():
        return tensor.view(-1).narrow(0, start, count), None
    indices = torch.unravel_index(
        torch.arange(start, start + count, device=tensor.device), tensor.shape
    )
    return tensor[indices], indices


def _vocab_model_transfers(key, spec, stages, topology, cells, loading):
    rows, *tail = spec.shape
    width = prod(tail)
    padded = spec.vocab_padded_rows
    assert padded is not None
    tp = topology.tp_size
    for stage, dp_rank in product(stages, range(topology.dp_cp_size)):
        physical, canonical = [], []
        for t in range(tp):
            rank = cells[stage, t, dp_rank]
            physical.append(
                (
                    rank,
                    *optim._physical_vocab_interval(
                        rows, width, padded, t, 0, padded * width
                    ),
                )
            )
            canonical.append((rank, *optim._vocab_interval(rows, width, tp, t)))
        yield from optim._vocab_transfers(key, physical, canonical, loading=loading)


def _vocab_peer_transfers(transfers, rank, width, source, target):
    # Iterate inside prepare_round's collective error boundary. Intersections
    # are whole rows, so even strided local copies need no index tensors.
    for item in transfers:
        if item.sender != item.receiver:
            yield item
        elif item.sender == rank:
            count = item.count // width
            src = source.narrow(0, item.input_offset // width, count)
            target.narrow(0, item.output_offset // width, count).copy_(src)


def _exchange_one_vocab_key(
    ctx, transport, key, spec, key_owners, topology, cells, source, target, loading
):
    rows = spec.shape[0]
    start, end = optim._chunk(rows, topology.tp_size, topology.tp_rank)
    if _local_vocab_rows(spec, topology.tp_size):
        if loading:
            runtime._collective(
                ctx,
                lambda: (
                    target.narrow(0, 0, end - start).copy_(source)
                    if target is not None
                    else None
                ),
                label="Megatron vocabulary model copy",
            )
        return
    limit = max(1, optim._WINDOW_BUDGET // spec.dtype.itemsize)

    transfers = _vocab_model_transfers(key, spec, key_owners, topology, cells, loading)
    peers = _vocab_peer_transfers(
        transfers, transport.rank, prod(spec.shape[1:]), source, target
    )
    batches = optim._batches(peers, limit)

    def consume(item, payload):
        assert target is not None
        dest, indices = _flat_slice(target, item.output_offset, item.count)
        if indices is None:
            dest.copy_(payload)
        else:
            target[indices] = payload.to(target.device)

    def prepare_round(pending):
        if pending is not None:
            optim._unpack_exchange(pending, consume)
        batch = next(batches, None)
        if batch is None:
            return None
        sends = sum(item.count for item in batch if item.sender == transport.rank)
        receives = sum(item.count for item in batch if item.receiver == transport.rank)
        send = torch.empty(sends, dtype=spec.dtype, device=transport.device)
        receive = torch.empty(receives, dtype=spec.dtype, device=transport.device)
        return optim._pack_exchange(
            transport,
            batch,
            lambda item: _flat_slice(source, item.input_offset, item.count)[0],
            send,
            receive,
        )

    guard = (
        torch.cuda.device(transport.device)
        if transport.device.type == "cuda"
        else nullcontext()
    )
    with guard:
        _run_vocab_exchange_loop(ctx, transport, prepare_round)


def _run_vocab_exchange_loop(ctx, transport, prepare_round):
    pending = None
    while True:
        pending = runtime._collective(
            ctx,
            lambda: prepare_round(pending),
            label="Megatron vocabulary model exchange",
        )
        if pending is None:
            break
        optim._exchange_packed(transport, pending)


@torch.no_grad()
def _exchange_model_vocab(
    ctx, topology, cells, owners, specs, physical, canonical, *, loading
):
    transport = optim._vocab_transport(ctx)
    for key, spec in specs.items():
        if spec.vocab_padded_rows is None:
            continue
        source, target = (
            (canonical.get(key), physical.get(key))
            if loading
            else (physical.get(key), canonical.get(key))
        )
        _exchange_one_vocab_key(
            ctx,
            transport,
            key,
            spec,
            owners[key],
            topology,
            cells,
            source,
            target,
            loading,
        )


def _reserve_file_bytes(fd: int, nbytes: int) -> None:
    if nbytes <= 0:
        return
    fallocate = getattr(os, "posix_fallocate", None)
    if fallocate is not None:
        fallocate(fd, 0, nbytes)
        return
    remaining = nbytes
    zeros = b"\x00" * min(remaining, 1024 * 1024)
    while remaining > 0:
        chunk = zeros if remaining >= len(zeros) else b"\x00" * remaining
        written = os.write(fd, chunk)
        if written <= 0:
            raise OSError("incomplete write reserving model staging file")
        remaining -= written


def _allocate_spool_tensor(
    path: str, shape: tuple[int, ...], dtype: torch.dtype
) -> Tensor:
    numel = prod(shape)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        _reserve_file_bytes(fd, numel * dtype.itemsize)
    finally:
        os.close(fd)
    return torch.from_file(path, shared=True, size=numel, dtype=dtype).view(shape)


def _merge_gathered_extra(extra_entries, extra_owners, gathered_payloads):
    payloads = {}
    for part in gathered_payloads:
        payloads.update(part)
    return _encode_extra_objects(extra_entries, extra_owners, payloads)


def _make_sync_model(topology, stages_to_sync, chunks, syncs):
    def sync_model():
        if topology.pp_rank in stages_to_sync:
            _sync_parameters(chunks, syncs)

    return sync_model


def _alloc_one_vocab_staging(live, spec, topology, *, loading, external):
    rows, *tail = spec.shape
    start, end = optim._chunk(rows, topology.tp_size, topology.tp_rank)
    if external:
        return torch.empty((end - start, *tail), dtype=live.dtype, device="meta")
    if not loading and _local_vocab_rows(spec, topology.tp_size):
        return live.narrow(0, 0, end - start)
    return live.new_empty((end - start, *tail))


def _alloc_model_spool_tensors(tensors, vocab_staging, spool_root, targets, staging):
    for index, (key, live) in enumerate(tensors.items()):
        if key in vocab_staging:
            continue
        targets[key] = live
        staging[key] = _allocate_spool_tensor(
            f"{spool_root}/{index}", tuple(live.shape), live.dtype
        )


def _pop_staging_tensors(accessor, vocab_staging, model_staging):
    for key in chain(vocab_staging, model_staging):
        accessor.tensors.pop(key, None)


class MegatronAdapter:
    def __init__(
        self,
        *,
        loading=False,
        common_only=False,
        data_accessor=None,
        unpadded_vocab_size: int | None = None,
    ):
        self.loading = loading
        self.common_only = common_only
        self.data_accessor = data_accessor
        self.unpadded_vocab_size = unpadded_vocab_size
        self.vocab_metadata: dict[str, Any] | None = None
        self.vocab_staging: dict[str, Tensor] = {}
        self.model_spool: TemporaryDirectory[str] | None = None
        self.model_staging: dict[str, Tensor] = {}
        self.model_targets: dict[str, Tensor] = {}
        self.staging_accessor = None
        self.commit_vocab = None
        self.optimizer: OptimizerState | None = None
        self.aliases: dict[str, str] = {}
        self.extra: Any = _ABSENT
        self.te_extra_bindings: list[Any] = []
        self.te_extra_entries: dict[str, Any] = {}
        self.te_extra_owners: dict[str, Any] = {}
        self.te_extra_pending: list[tuple[Callable[[Any], Any], Any]] = []
        self.sync_model = None

    def describe(self, checkpoint_state, ctx: RankContext) -> CheckpointState:
        def prepare():
            self.unpadded_vocab_size = _validate_unpadded_vocab_size(
                self.unpadded_vocab_size, common_only=self.common_only
            )
            return _validate_request(checkpoint_state, ctx, self.common_only)

        local = runtime._collective(
            ctx,
            prepare,
            label="Megatron model preparation",
        )
        intent = (
            local is not None,
            not self.common_only and "optimizer" in checkpoint_state,
            self.common_only,
            self.data_accessor is not None,
            self.loading,
            self.unpadded_vocab_size,
        )
        if any(other != intent for other in gather(ctx, intent)):
            raise ValueError(
                "ranks disagree on Megatron checkpoint components, DDP wrappers, or unpadded_vocab_size"
            )
        state = CheckpointState(framework="megatron")
        if local is not None:
            state.components.extend(self._describe_model(checkpoint_state, ctx, local))
        elif self.unpadded_vocab_size is not None:
            raise ValueError(
                "unpadded_vocab_size requires at least one vocabulary tensor"
            )
        if "extra_state" in checkpoint_state or self.common_only:
            state.rank_state["extra_state"] = (
                b""
                if self.loading
                else runtime.encode_extra_state(checkpoint_state["extra_state"])
            )
        return state

    def _gather_extra_objects(
        self, ctx, extra_entries, extra_owners, extra_writers, local_raw
    ):
        contributed = {
            (name, digest): local_raw[name]
            for (name, digest), writer in extra_writers.items()
            if writer == ctx.rank
        }
        gathered_payloads = gather(ctx, contributed)
        return runtime._collective(
            ctx,
            lambda: _merge_gathered_extra(
                extra_entries, extra_owners, gathered_payloads
            ),
            label="Megatron extra state encoding",
        )

    def _allocate_vocab_staging(self, tensors, specs, topology):
        vocab_meta = self.vocab_metadata
        assert vocab_meta is not None
        self.vocab_staging.update(
            {
                key: _alloc_one_vocab_staging(
                    tensors[key],
                    specs[key],
                    topology,
                    loading=self.loading,
                    external=self.data_accessor is not None,
                )
                for key in vocab_meta["keys"]
                if key in tensors
            }
        )
        if (
            self.loading
            and self.data_accessor is None
            and self.optimizer is not None
            and self.optimizer.has_aliased
        ):
            self._allocate_model_spool(tensors)

    def _allocate_model_spool(self, tensors):
        # Keep all model weights intact until the aliased master verdict.
        # Back non-vocabulary staging with preallocated files to avoid SIGBUS.
        spool_dir = os.environ.get("GDCP_MEGATRON_SPOOL_DIR") or None
        self.model_spool = TemporaryDirectory(
            prefix="gdcp-megatron-model-", dir=spool_dir
        )
        _alloc_model_spool_tensors(
            tensors,
            self.vocab_staging,
            self.model_spool.name,
            self.model_targets,
            self.model_staging,
        )
        assert self.optimizer is not None
        self.optimizer.model_staging = self.model_staging
        self.optimizer.vocab_staging = self.vocab_staging

    @torch.no_grad()
    def _apply_vocab_commit(self, tensors, specs, topology):
        for key in self.vocab_staging:
            target = tensors[key]
            rows = specs[key].shape[0]
            start = topology.tp_rank * target.shape[0]
            valid = max(0, min(rows - start, target.shape[0]))
            target.narrow(0, valid, target.shape[0] - valid).zero_()
        for key, live in self.model_targets.items():
            live.copy_(self.model_staging[key])

    def _make_vocab_commit(self, ctx, exchange, tensors, specs, topology):
        def commit():
            exchange()
            runtime._collective(
                ctx,
                lambda: self._apply_vocab_commit(tensors, specs, topology),
                label="Megatron vocabulary model commit",
            )

        return commit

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
        tensors, parameters, signature, extra, local_raw, self.te_extra_bindings = (
            runtime._collective(
                ctx,
                lambda: _model_tensors(
                    chunks, topology, tied, self.loading, self.unpadded_vocab_size
                ),
                label="Megatron model layout preparation",
            )
        )
        all_meta = self.data_accessor is not None and all(
            tensor.device.type == "meta" for tensor in tensors.values()
        )
        sync_flags = tuple(sync is not None for sync in syncs)
        reports = gather(ctx, (*signature, sync_flags, all_meta, extra))
        specs, owners, self.aliases, meshes = runtime._collective(
            ctx,
            lambda: _agree_inventory(
                reports, cells, expert_cells, group_reports, topology, tied, ctx
            ),
            label="Megatron model inventory agreement",
        )
        extra_entries, extra_owners, extra_writers = runtime._collective(
            ctx,
            lambda: _agree_extra(
                (report[4] for report in reports), group_reports, loading=self.loading
            ),
            label="Megatron extra state agreement",
        )
        model_objects: dict[str, Any] = {
            "aliases": self.aliases,
            "_gdcp_megatron_model": 1,
        }
        if self.unpadded_vocab_size is not None:
            self.vocab_metadata = _vocab_metadata(specs, self.unpadded_vocab_size)
            model_objects.update(_gdcp_megatron_model=2, vocab=self.vocab_metadata)
        if self.loading:
            self.te_extra_entries, self.te_extra_owners = extra_entries, extra_owners
        elif extra_writers:
            self._attach_extra_objects(
                model_objects,
                ctx,
                extra_entries,
                extra_owners,
                extra_writers,
                local_raw,
            )
        shape_hints = {
            key: "padded vocabulary size changed; use the same padded vocabulary size across TP sizes"
            for key, spec in specs.items()
            if spec.vocab and self.unpadded_vocab_size is None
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
            if any(reports[rank][2]) and not reports[rank][3]
        }
        if stages_to_sync:
            self._configure_sync(ctx, topology, stages_to_sync, chunks, syncs)

        if self.vocab_metadata is not None:
            tensors = self._stage_model_vocab(
                tensors, specs, owners, cells, topology, ctx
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
                model_objects,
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
        if self.commit_vocab is not None:
            self.staging_accessor = model_component.source_accessor
        if self.optimizer is None:
            return [model_component]
        if self.loading:
            placeholder = runtime.build_component(
                "optimizer", {}, {}, ctx, describe=describe
            )
            return [model_component, placeholder]
        return [model_component, self.optimizer.save_component()]

    def _attach_extra_objects(
        self, model_objects, ctx, extra_entries, extra_owners, extra_writers, local_raw
    ):
        encoded = self._gather_extra_objects(
            ctx, extra_entries, extra_owners, extra_writers, local_raw
        )
        if encoded:
            model_objects[_TE_EXTRA] = encoded

    def _configure_sync(self, ctx, topology, stages_to_sync, chunks, syncs):
        sync_model = _make_sync_model(topology, stages_to_sync, chunks, syncs)
        if self.loading:
            self.sync_model = sync_model
            return
        runtime._collective(ctx, sync_model, label="Megatron parameter sync")

    def _stage_model_vocab(self, tensors, specs, owners, cells, topology, ctx):
        runtime._collective(
            ctx,
            lambda: self._allocate_vocab_staging(tensors, specs, topology),
            label="Megatron vocabulary model staging",
        )
        if self.data_accessor is None:
            self._schedule_vocab_exchange(ctx, topology, cells, owners, specs, tensors)
        return runtime._collective(
            ctx,
            lambda: tensors | self.vocab_staging | self.model_staging,
            label="Megatron vocabulary inventory merge",
        )

    def _schedule_vocab_exchange(self, ctx, topology, cells, owners, specs, tensors):
        exchange = partial(
            _exchange_model_vocab,
            ctx,
            topology,
            cells,
            owners,
            specs,
            tensors,
            self.vocab_staging,
            loading=self.loading,
        )
        if self.loading:
            self.commit_vocab = self._make_vocab_commit(
                ctx, exchange, tensors, specs, topology
            )
            return
        exchange()

    def validate_vocab(self, model_objects):
        version = model_objects.get("_gdcp_megatron_model")
        requested = self.unpadded_vocab_size
        if version == 1 and requested is not None:
            raise ValueError(
                "Megatron checkpoint was saved without unpadded_vocab_size"
            )
        if version == 1:
            return
        if type(version) is not int or version != 2:
            raise ValueError(
                "checkpoint lacks GDCP Megatron model schema version 1 or 2"
            )
        saved = model_objects.get("vocab")
        if (
            not isinstance(saved, dict)
            or saved.keys() != {"unpadded_vocab_size", "keys"}
            or type(saved["unpadded_vocab_size"]) is not int
            or saved["unpadded_vocab_size"] < 1
        ):
            raise ValueError("invalid GDCP Megatron vocabulary metadata")
        rows = saved["unpadded_vocab_size"]
        if requested != rows:
            raise ValueError(
                f"Megatron checkpoint was saved with unpadded_vocab_size={rows}. "
                f"Load with unpadded_vocab_size={rows} (received {requested!r})"
            )
        if saved != self.vocab_metadata:
            raise ValueError("Megatron vocabulary keys differ from the checkpoint")

    def release_model_staging(self):
        self.commit_vocab = None
        if self.staging_accessor is not None:
            # The source mapping and the accessor request share this inventory.
            _pop_staging_tensors(
                self.staging_accessor, self.vocab_staging, self.model_staging
            )
            self.staging_accessor = None
        self.vocab_staging.clear()
        self.model_staging.clear()
        self.model_targets.clear()
        if self.model_spool is not None:
            self.model_spool.cleanup()
            self.model_spool = None

    def optimizer_validator(self, checkpoint_state, state, ctx):
        if self.optimizer is None:
            return None
        return partial(self.optimizer.prepare_load, state)

    def prepare_restore(self, checkpoint_state, objects):
        if "model" not in checkpoint_state or self.common_only:
            return
        model_objects = objects.get("model", {})
        self.validate_vocab(model_objects)
        if model_objects.get("aliases", {}) != self.aliases:
            raise ValueError(
                "Megatron tied parameter aliases do not match the checkpoint"
            )
        self.te_extra_pending = _prepare_extra_restore(
            model_objects.get(_TE_EXTRA, {}),
            self.te_extra_entries,
            self.te_extra_owners,
            self.te_extra_bindings,
        )

    def prepare_rank_state(self, blobs):
        if "extra_state" in blobs:
            self.extra = runtime.decode_extra_state(blobs["extra_state"])

    def restore(self, checkpoint_state, loaded):
        for restore, value in self.te_extra_pending:
            restore(value)
        if self.optimizer is not None:
            self.optimizer.restore()
        if self.extra is not _ABSENT:
            checkpoint_state["extra_state"] = self.extra


def _prepare_save_state(
    checkpoint_state,
    ctx,
    route,
    dtype,
    data_accessor,
    check_model,
    *,
    unpadded_vocab_size=None,
):
    state = MegatronAdapter(
        data_accessor=data_accessor, unpadded_vocab_size=unpadded_vocab_size
    ).describe(checkpoint_state, ctx)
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


def save_checkpoint(
    path,
    checkpoint_state,
    global_steps=None,
    *,
    unpadded_vocab_size: int | None = None,
    **kwargs,
):
    return runtime.save_checkpoint(
        path,
        checkpoint_state,
        global_steps,
        prepare_save_state=partial(
            _prepare_save_state, unpadded_vocab_size=unpadded_vocab_size
        ),
        verify_model_replicas=partial(_verify_replicas, name="model"),
        prepare_model_snapshots=partial(_verify_replicas, name="model", fuse=True),
        verify_optimizer_replicas=lambda state, ctx: _verify_replicas(
            state.components, ctx, "optimizer"
        ),
        select_submesh_writers=_verify_objects,
        framework="megatron",
        **kwargs,
    )


def _manifest_optimizer_summary(manifest, opt_table):
    order = []
    for row in opt_table.named_d_tensors:
        meta = global_tensor_meta_of(row)
        order.append([row.global_tensor_id, list(meta.global_shape), meta.dtype])
    return {
        "order": order,
        "logical_shapes": manifest.logical_shapes.get("optimizer", {}),
        "objects": manifest.component_objects.get("optimizer"),
    }


def _hf_optimizer_summary(selected, objects, opt_tensors):
    headers = runtime.hf.read_headers(selected)
    keys = (
        opt_tensors
        if opt_tensors is not None
        else {key for key in headers if key.startswith("optimizer.")}
    )
    return {
        "order": [
            [key, headers[key]["shape"], headers[key]["dtype"]]
            for key in sorted(keys)
            if key in headers
        ],
        "inventory": sorted(opt_tensors) if opt_tensors is not None else None,
        "objects": objects.get("optimizer"),
    }


def _load_agreement_digest(selected, dispatch, state, adapter, snapshot):
    want_optimizer = any(c.name == "optimizer" for c in state.components)
    if dispatch == "hf":
        objects, opt_tensors = runtime.hf._load_objects(selected, {"model"})
        model_objects = objects.get("model", {})
        opt_summary = (
            _hf_optimizer_summary(selected, objects, opt_tensors)
            if want_optimizer and "optimizer" in objects
            else None
        )
    else:
        manifest, rebuilt = snapshot.contents
        model_objects = manifest.component_objects.get("model", {})
        if _TE_EXTRA in model_objects:
            state.components[0].objects[_TE_EXTRA] = None
        opt_pair = rebuilt.get("optimizer")
        opt_summary = (
            _manifest_optimizer_summary(manifest, opt_pair[0])
            if opt_pair is not None
            else None
        )
    runtime.core._validate_load_call(lambda: adapter.validate_vocab(model_objects))
    if not want_optimizer or opt_summary is None:
        return None
    return sha256(runtime.desc.json_bytes(opt_summary)).hexdigest()


def _dispatch_load(
    selected, options, state, ctx, preflight, validate_groups, common_only, snapshot
):
    if options["dispatch"] == "hf":
        return runtime.hf._load_agreed(
            selected,
            state,
            ctx,
            preflight=preflight,
            validate_groups=validate_groups,
            optional_rank_state=common_only,
        )
    backend = None
    if options["dispatch"] == "dcp":
        from .dcp import DcpBackend

        backend = DcpBackend()
    return runtime.core._load_agreed(
        selected,
        state,
        ctx,
        backend=backend,
        manifest=snapshot,
        preflight=preflight,
        validate_groups=validate_groups,
        optional_rank_state=common_only,
    )


def _run_megatron_load(
    root,
    checkpoint_state,
    adapter,
    ctx,
    common_only,
    data_accessor,
    collective_fn,
    finish_fn,
):
    state = collective_fn(ctx, lambda: adapter.describe(checkpoint_state, ctx))
    validate_groups = adapter.optimizer_validator(checkpoint_state, state, ctx)

    def preflight(objects):
        runtime._collective(
            ctx,
            lambda: adapter.prepare_restore(checkpoint_state, objects),
            label="Megatron model checkpoint metadata",
        )
        if adapter.sync_model is not None and adapter.model_spool is None:
            runtime._collective(
                ctx, adapter.sync_model, label="Megatron parameter sync"
            )
        return adapter.prepare_rank_state

    snapshot = None

    def load_options(local):
        nonlocal snapshot
        options = runtime._load_agreement_options(
            local,
            state,
            preflight,
            validate_groups,
            common_only,
            data_accessor is not None,
            allow_native_formats=False,
        )
        if not state.components:
            return options
        selected = local / options.get("generation", "")
        if options["dispatch"] != "hf":
            snapshot = runtime.desc._ManifestSnapshot(
                selected, runtime.core._component_names(state)
            )
        schedule_digest = _load_agreement_digest(
            selected, options["dispatch"], state, adapter, snapshot
        )
        if schedule_digest is not None:
            options["megatron_optimizer_schedule"] = schedule_digest
        return options

    with ExitStack() as stack:
        local, options = runtime._unwrap(
            runtime.core._read_agreement(
                stack,
                root,
                state,
                ctx,
                load_options,
                latest=True,
                allow_native_formats=False,
            )
        )
        selected = local / options.get("generation", "")
        result = _dispatch_load(
            selected,
            options,
            state,
            ctx,
            preflight,
            validate_groups,
            common_only,
            snapshot,
        )
    runtime._unwrap(result)
    collective_fn(ctx, lambda: finish_fn(state))
    if adapter.sync_model is not None and adapter.model_spool is not None:
        runtime._collective(ctx, adapter.sync_model, label="Megatron parameter sync")
    if adapter.commit_vocab is not None:
        adapter.commit_vocab()
        runtime._collective(
            ctx,
            adapter.release_model_staging,
            label="Megatron vocabulary staging cleanup",
        )
    collective_fn(ctx, lambda: adapter.restore(checkpoint_state, state))


def load_checkpoint(
    path,
    checkpoint_state,
    common_only=False,
    *,
    unpadded_vocab_size: int | None = None,
    process_group=None,
    data_accessor=None,
    _preflight=None,
    context_fn=runtime._context,
    collective_fn=runtime._collective,
    finish_fn=runtime._finish,
):
    ctx = context_fn(process_group)
    adapter = MegatronAdapter(
        loading=True,
        common_only=common_only,
        data_accessor=data_accessor,
        unpadded_vocab_size=unpadded_vocab_size,
    )

    def prepare_target():
        if _preflight is not None:
            _preflight()
        return runtime._hdfs.checkpoint_path(path)

    root = collective_fn(ctx, prepare_target)
    try:
        _run_megatron_load(
            root,
            checkpoint_state,
            adapter,
            ctx,
            common_only,
            data_accessor,
            collective_fn,
            finish_fn,
        )
    finally:
        adapter.release_model_staging()
