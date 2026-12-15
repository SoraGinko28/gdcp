"""Shared PyTorch checkpoint preparation and dispatch."""

import io
from collections.abc import Callable, Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import cache, cached_property, partial
from math import prod
from types import MappingProxyType
from typing import TypeVar, cast

import numpy as np
import torch
from gdtensor_conn._torch_dist import dist
from torch.distributed.tensor import DTensor

from gdtensor.access import DTensorDataAccessor
from gdtensor.builder import (
    ArrangedMesh,
    DTensorTable,
    Err,
    LiteralMesh,
    NamedDTensor,
    Replicate,
    ReshapedMesh,
)
from gdtensor.tag import WorldSize
from gdtensor_conn._geometry import _mesh, naive_of, owned_axes
from gdtensor_conn._runs import axis_runs_to_intervals
from gdtensor_conn.coord import GlooCoordinator, NcclCoordinator

from .. import _hdfs, core, desc, hf
from ..access import DataAccessorRequest
from ..checkpointer import _save_route
from ..state import Component, RankContext
from . import optimizer_state as _optim
from ._process_groups import unwrap_group
from .access_checks import owned_digest
from .torch_access import TorchAccessor


_DTYPES = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.uint16: "U16",
    torch.uint32: "U32",
    torch.uint64: "U64",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}


def _context(process_group=None) -> RankContext:
    if process_group == dist.GroupMember.NON_GROUP_MEMBER:
        raise ValueError("current rank is not a member of process_group")
    if process_group is not None and not isinstance(process_group, dist.ProcessGroup):
        raise TypeError("process_group must be a torch.distributed.ProcessGroup")
    if not dist.is_initialized():
        if process_group is not None:
            raise ValueError("process_group requires initialized torch.distributed")
        return RankContext(0, 1)
    backends = dist.get_backend(process_group).lower().split(",")
    if "gloo" in backends or "cpu:gloo" in backends:
        coordinator = GlooCoordinator(process_group)
    elif "nccl" in backends or "cuda:nccl" in backends:
        selected = dist.group.WORLD if process_group is None else process_group
        bound = unwrap_group(selected).bound_device_id if selected is not None else None
        device = bound.index if bound is not None else None
        coordinator = NcclCoordinator(
            torch.cuda.current_device() if device is None else device, process_group
        )
    else:
        raise NotImplementedError("process group must provide CPU Gloo or CUDA NCCL")
    members = (
        None
        if process_group is None
        else tuple(dist.get_process_group_ranks(process_group))
    )
    return RankContext(
        dist.get_rank(process_group),
        dist.get_world_size(process_group),
        coordinator,
        members,
    )


def _unwrap(result):
    if type(result) is Err:
        if isinstance(result.value, core._LoadValidationError):
            raise result.value.cause
        raise RuntimeError(result.value.msg)
    return result.value


T = TypeVar("T")


def _collective(ctx, action: Callable[[], T], *, label: str = "state preparation") -> T:
    value, error = None, None
    try:
        value = action()
    except BaseException as exc:
        error = exc
    ok = error is None
    if ctx.coordinator is not None:
        ok = ctx.coordinator.vote(ok)
    if error is not None:
        raise error
    if not ok:
        raise RuntimeError(f"another rank failed during {label}")
    return cast(T, value)


def _compute_mesh(key, ranks, shape, ctx):
    expected = ctx.global_ranks or tuple(range(ctx.world_size))
    members = set(ranks)
    if len(members) != len(ranks) or not members <= set(expected):
        raise ValueError(f"{key}: device mesh must match the checkpoint process_group")
    group_ranks = {member: rank for rank, member in enumerate(expected)}
    return _local_mesh(tuple(group_ranks[r] for r in ranks), shape, ctx.world_size)


def _local_mesh(ranks, shape, world_size):
    mesh = (
        ArrangedMesh(WorldSize(world_size))
        if ranks == tuple(range(world_size))
        else LiteralMesh(list(ranks), WorldSize(world_size))
    )
    return ReshapedMesh(mesh, list(shape)) if len(shape) > 1 else mesh


def _submesh_entries(state, world_size):
    @cache
    def subgrid(mesh):
        cells = _mesh(mesh)
        if cells.size < world_size:
            return tuple(cells.ravel().tolist()), cells.shape
        return None

    return {
        (component.name, named.global_tensor_id): (
            named.d_tensor,
            component,
            grid,
        )
        for component in state.components
        for named in component.table.named_d_tensors
        if (grid := subgrid(named.d_tensor.mesh)) is not None
    }


def _writer_mesh(key, reports, members):
    records = [report[key] for report in reports]
    groups = {ranks for ranks, _ in records}
    first = records[0][0]
    if len(groups) == 1:
        return first
    # Separate submeshes can carry replicas of one checkpoint key. Validate
    # every corresponding shard before allowing one submesh to publish it.
    if sum(map(len, groups)) != len(members) or set().union(*groups) != set(members):
        raise ValueError(f"{key}: parameter meshes must form disjoint groups")
    reference = {}
    for rank, (ranks, digest) in zip(members, records, strict=True):
        if rank not in ranks or len(ranks) != len(first):
            raise ValueError(f"{key}: inconsistent parameter mesh membership")
        coordinate = ranks.index(rank)
        if reference.setdefault(coordinate, digest) != digest:
            raise ValueError(
                f"{key}: same checkpoint key has different values on its parameter meshes"
            )
    return first


def _select_submesh_writers(state, ctx, *, metadata_hook=None, collective_fn=None):
    if ctx.world_size == 1 or ctx.coordinator is None:
        return
    collective = collective_fn or _collective
    entries = collective(ctx, lambda: _submesh_entries(state, ctx.world_size))
    if ctx.coordinator.vote(not entries):
        return
    local = {key: ranks for key, (_, _, (ranks, _)) in entries.items()}
    coordinator = ctx.coordinator
    device = (
        torch.cuda.device(coordinator.device_index)
        if isinstance(coordinator, NcclCoordinator)
        else nullcontext()
    )
    with device:
        memberships = [{} for _ in range(ctx.world_size)]
        dist.all_gather_object(memberships, local, group=coordinator.group)
        if any(report.keys() != local.keys() for report in memberships):
            raise ValueError("ranks disagree on parameter mesh checkpoint keys")
        competing = {
            key for key in local if len({report[key] for report in memberships}) > 1
        }
        digests = [{} for _ in memberships]
        if competing:
            local_digests = collective(
                ctx,
                lambda: {
                    key: owned_digest(entries[key][1], key[1])
                    for key in competing
                    if ctx.rank in local[key]
                },
            )
            dist.all_gather_object(digests, local_digests, group=coordinator.group)
    reports = [
        {key: (ranks, digest.get(key)) for key, ranks in report.items()}
        for report, digest in zip(memberships, digests, strict=True)
    ]
    members = range(ctx.world_size)
    for key, (layout, _, (_, shape)) in entries.items():
        if metadata_hook is not None:
            metadata_hook(state, key, reports, ctx)
        layout.mesh = _local_mesh(
            _writer_mesh(key, reports, members), shape, ctx.world_size
        )


@dataclass(frozen=True)
class _Ownership:
    shape: tuple
    width: int
    axes: tuple | None
    nbytes: int

    @cached_property
    def box(self):
        if self.nbytes and all(len(runs) == 1 for runs in self.axes):
            lo = tuple(runs[0][0] for runs in self.axes)
            hi = tuple(runs[0][1] for runs in self.axes)
            return self.shape, lo, hi
        return None

    @cached_property
    def intervals(self):
        # Keep rectangular plain tensors lazy. DTensors and explicit ownership
        # queries flatten the already resolved runs just once per geometry.
        if self.nbytes:
            result = axis_runs_to_intervals(
                self.shape, [list(runs) for runs in self.axes]
            )
        else:
            result = np.empty((0, 2), dtype=np.int64)
        result.setflags(write=False)
        return result

    @cached_property
    def byte_intervals(self):
        return tuple(
            (int(start) * self.width, int(end) * self.width)
            for start, end in self.intervals
        )


class _LazyOwnership(Mapping[str, tuple[tuple[int, int], ...]]):
    """Materialize global byte interval tuples only when callers index a key."""

    def __init__(self, entries, rank: int):
        self._entries = entries
        self._rank = rank
        self._cache: dict[str, tuple[tuple[int, int], ...]] = {}

    def __getitem__(self, key: str) -> tuple[tuple[int, int], ...]:
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out = self._entries[key].byte_intervals
        self._cache[key] = out
        return out

    def __iter__(self):
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def has_owned(self, key: str) -> bool:
        return self._entries[key].nbytes > 0

    def nbytes(self, key: str) -> int:
        return self._entries[key].nbytes

    def replica_key(self, key: str):
        entry = self._entries[key]
        return entry.nbytes, entry.axes if entry.nbytes else None


def _ownership_entry(named, rank, templates):
    tensor = naive_of(named)
    meta = tensor.global_tensor_meta
    shape = tuple(meta.global_shape)
    key = id(tensor.mesh), shape, tuple(tensor.placements), meta.itemsize, rank
    if key not in templates:
        axes = owned_axes(named, "compute", rank)
        nbytes = 0
        if axes is not None:
            axes = tuple(tuple(runs) for runs in axes)
            nbytes = (
                prod(sum(stop - start for start, stop in runs) for runs in axes)
                * meta.itemsize
            )
        templates[key] = _Ownership(shape, meta.itemsize, axes, nbytes)
    return templates[key]


def build_component(
    name,
    tensors,
    objects,
    ctx,
    scalar_meshes=None,
    *,
    describe,
    aliases: dict[str, str] | None = None,
    needs_intervals=None,
    data_accessor=None,
    loading=False,
    global_inventory=False,
) -> Component:
    scalar_meshes = scalar_meshes or {}
    by_canonical = {}
    for alias, canonical in (aliases or {}).items():
        by_canonical.setdefault(canonical, []).append(alias)
    if needs_intervals is None:
        needs_intervals = _needs_intervals
    entries = [
        NamedDTensor(
            key,
            describe(key, tensor, ctx, scalar_meshes.get(key)),
            by_canonical.get(key, []),
        )
        for key, tensor in tensors.items()
    ]
    logical_shapes = {key: [] for key, tensor in tensors.items() if tensor.ndim == 0}
    tensors = dict(tensors)
    templates = {}
    ownership_entries = {}
    boxes = {}
    intervals = {}
    for named in entries:
        key = named.global_tensor_id
        tensor = tensors[key]
        entry = _ownership_entry(named, ctx.rank, templates)
        ownership_entries[key] = entry
        if global_inventory and entry.axes is None:
            tensors[key] = torch.empty((0,), dtype=tensor.dtype, device="meta")
            intervals[key] = entry.intervals
        elif needs_intervals(named, tensor):
            if not isinstance(tensor, DTensor) and entry.box is not None:
                boxes[key] = entry.box
            else:
                intervals[key] = entry.intervals
    ownership = _LazyOwnership(ownership_entries, ctx.rank)
    mapping = TorchAccessor(tensors, boxes, intervals)
    request = DataAccessorRequest(
        name,
        "load" if loading else "save",
        MappingProxyType(tensors),
        ownership,
        mapping.local_offset,
        mapping.local_tile,
    )
    accessor = _prepare_accessor(request, mapping, data_accessor)
    component = Component(
        name,
        DTensorTable(entries),
        accessor,
        objects,
        data_request=request,
        source_accessor=mapping if data_accessor is None else None,
    )

    component.logical_shapes = logical_shapes
    return component


def _prepare_accessor(request, mapping, factory):
    if factory is None:
        _require_readable_storage(request.tensors, request.ownership)
        return mapping
    accessor = factory(request)
    if not isinstance(accessor, DTensorDataAccessor):
        raise TypeError("data_accessor must return a DTensorDataAccessor")
    return accessor


def _has_owned(ownership, key):
    checker = getattr(ownership, "has_owned", None)
    return checker(key) if checker is not None else bool(ownership[key])


def _require_readable_storage(tensors, ownership):
    for key, tensor in tensors.items():
        if _has_owned(ownership, key) and tensor.device.type == "meta":
            raise ValueError(
                f"{key}: tensor has no readable storage; a data_accessor is required"
            )


def _needs_intervals(named, tensor):
    return isinstance(tensor, DTensor) or any(
        type(placement) is not Replicate for placement in naive_of(named).placements
    )


def _verify_replicas(
    components,
    ctx,
    *,
    component_name,
    is_ambiguous,
    mismatch_message,
    collective_fn=None,
):
    collective = collective_fn or _collective
    for component in components:
        if component.name != component_name:
            continue
        assert component.data_request is not None
        pending = {
            key: value
            for key, value in component.data_request.tensors.items()
            if is_ambiguous(key, value)
        }
        empty = not pending
        if ctx.coordinator is not None:
            empty = ctx.coordinator.vote(empty)
        if not empty:
            reports = collective(
                ctx, lambda: _optim.plain_replica_report(pending, component)
            )
            _optim.compare_plain_replicas(reports, ctx, mismatch_message)


def encode_extra_state(value) -> bytes:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def decode_extra_state(blob: bytes):
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)


def _finish(state):
    for component in state.components:
        finish = getattr(component.accessor, "finish", None)
        if finish is not None:
            finish()


def save_checkpoint(
    path,
    checkpoint_state,
    global_steps=None,
    *,
    checkpoint_format="safetensors",
    hf_dtype=None,
    max_shard_size=None,
    process_group=None,
    data_accessor=None,
    allow_divergent_model_replicas=False,
    _preflight=None,
    context_fn=_context,
    prepare_save_state,
    collective_fn=_collective,
    verify_model_replicas,
    prepare_model_snapshots=None,
    verify_optimizer_replicas,
    select_submesh_writers,
    finish_fn=_finish,
    framework="fsdp2",
):
    ctx = context_fn(process_group)

    def prepare():
        if data_accessor is not None and hf_dtype is not None:
            raise ValueError(
                "data_accessor cannot be combined with hf_dtype or fp32 master export"
            )
        if data_accessor is not None and not callable(data_accessor):
            raise TypeError("data_accessor must be a factory")
        if _preflight is not None:
            return _preflight()
        return path, _save_route(checkpoint_format, hf_dtype, max_shard_size)

    root, route = collective_fn(ctx, prepare)

    def options():
        return {
            **_save_agreement_options(route, max_shard_size, hf_dtype),
            "framework": framework,
            "custom data accessor": data_accessor is not None,
            "allow_divergent_model_replicas": allow_divergent_model_replicas,
        }

    def describe():
        if route == "HF weights":
            components, keys = ("model",), ()
        else:
            state_keys = checkpoint_state if isinstance(checkpoint_state, dict) else {}
            components = tuple(
                name for name in ("model", "optimizer") if name in state_keys
            )
            keys = ("extra_state",) if "extra_state" in state_keys else ()
        return core._save_request(root, ctx, components, keys, options)

    snapshot, components, keys = _unwrap(core._agree(ctx, describe))

    if isinstance(root, _hdfs.HdfsPath):
        collective_fn(ctx, _hdfs.require_client)

    def materialize():
        state, metadata, replaced_model = prepare_save_state(
            checkpoint_state,
            snapshot,
            route,
            hf_dtype,
            data_accessor,
            not allow_divergent_model_replicas and snapshot.world_size > 1,
        )
        if state.framework == "fsdp2":
            state.framework = framework
        state.global_steps = global_steps
        rank_state = dict(state.rank_state)
        core._validate_state(state, rank_state=rank_state)
        if (
            core._component_names(state) != components
            or tuple(sorted(rank_state)) != keys
        ):
            raise ValueError(
                "checkpoint components or rank_state keys changed during state preparation"
            )
        return (
            core._SaveAgreement(root, state, ctx, snapshot, rank_state, components),
            metadata,
            replaced_model,
        )

    agreement, write_metadata, replaced_model = collective_fn(ctx, materialize)
    verify_optimizer_replicas(agreement.state, snapshot)
    gate = None
    if (
        not allow_divergent_model_replicas
        and snapshot.coordinator is not None
        and snapshot.world_size > 1
    ):
        prepare = verify_model_replicas
        if (
            prepare_model_snapshots is not None
            and data_accessor is None
            and replaced_model is None
            and not isinstance(root, _hdfs.HdfsPath)
        ):
            prepare = prepare_model_snapshots
        gate = prepare(agreement.state.components, snapshot)
        if replaced_model is not None:
            verify_model_replicas((replaced_model,), snapshot)
    with ExitStack() as cleanup:
        if gate is not None:
            agreement.verify_model = gate.verify
            cleanup.callback(gate.close)
            # Preserve replica error precedence if planning or opening staging fails.
            cleanup.callback(gate.verify)
        if components and snapshot.coordinator is not None:
            select_submesh_writers(agreement.state, snapshot)
            _unwrap(core._agree(snapshot, lambda: (None, agreement.writer_fields())))
        if route == "safetensors":
            result = core._save_agreed(root, agreement)
        elif route == "dcp":
            from . import dcp

            result = dcp._save_agreed(root, agreement)
        else:
            result = hf._save_agreed(root, agreement, max_shard_size, write_metadata)
        _unwrap(result)
        if route != "HF weights":
            collective_fn(ctx, lambda: finish_fn(agreement.state))


def _save_agreement_options(route, max_shard_size, dtype):
    if route in ("hf", "HF weights"):
        options = hf._save_options(max_shard_size, dtype)
    elif route == "dcp":
        from .dcp import DcpBackend

        options = {"format": DcpBackend.format}
    else:
        options = {"format": "safetensors"}
    return {"dispatch": route, **options}


def _native_formats(root):
    native_dcp = _hdfs.is_file(root / ".metadata") or any(
        _hdfs.is_file(root / name / ".metadata") for name in ("model", "optimizer")
    )
    return hf._has_native_files(root), native_dcp


def _load_format(
    root, state, *, allow_native_formats: bool = True, manifest_format=None
):
    core._require_not_pending(root)
    marker = desc._completion_marker(root)
    if marker == desc.MANIFEST_NAME:
        if not state.components:
            return "safetensors"
        if manifest_format is not None:
            return manifest_format(root)
        return desc._manifest_format(desc._manifest_header(root))
    if marker == desc.HF_COMMITTED_NAME:
        return "hf"
    if not allow_native_formats:
        return None
    native_hf, native_dcp = _native_formats(root)
    if native_hf and native_dcp:
        raise ValueError("ambiguous checkpoint format: native HF and DCP files")
    if native_hf:
        return "hf"
    if native_dcp:
        return "dcp"
    return None


def _latest_step(root):
    for entry in desc.numbered_generations(root.iterdir()):
        if entry.is_symlink() or (entry / desc.PENDING_NAME).exists():
            continue
        if desc._completion_marker(entry) is not None:
            return entry
    raise ValueError(f"no committed global_step_N checkpoint in {root}")


def _load_agreement_options(
    path,
    state,
    preflight,
    validate_groups,
    common_only,
    custom_accessor=False,
    *,
    allow_native_formats: bool = True,
    manifest_format=None,
):
    fmt = _load_format(
        path,
        state,
        allow_native_formats=allow_native_formats,
        manifest_format=manifest_format,
    )
    options = {"custom data accessor": custom_accessor}
    if fmt is None and not allow_native_formats and any(_native_formats(path)):
        message = f"{path}: native HF/DCP formats are not supported; expected a GDCP checkpoint"
        raise core._Failure(core._LoadValidationError(ValueError(message)))
    if fmt is None and path.is_dir() and not desc.STEP_DIRECTORY.fullmatch(path.name):
        path = _latest_step(path)
        options["generation"] = path.name
        fmt = _load_format(
            path,
            state,
            allow_native_formats=allow_native_formats,
            manifest_format=manifest_format,
        )
    if fmt is None:
        raise ValueError(
            f"missing checkpoint completion marker or native format files in {path}"
        )
    if fmt == "dcp":
        from .dcp import _load_storage_format

        return core._load_options(
            _load_storage_format(path),
            preflight,
            validate_groups,
            dispatch=fmt,
            **options,
        )
    return core._load_options(
        fmt, preflight, validate_groups, optional=common_only, dispatch=fmt, **options
    )


def load_checkpoint(
    path,
    checkpoint_state,
    common_only=False,
    *,
    process_group=None,
    data_accessor=None,
    _preflight=None,
    context_fn=_context,
    adapter_factory,
    allow_native_formats: bool = True,
    collective_fn=_collective,
    finish_fn=_finish,
):
    ctx = context_fn(process_group)
    adapter = adapter_factory(
        loading=True, common_only=common_only, data_accessor=data_accessor
    )

    def prepare_target():
        if _preflight is not None:
            _preflight()
        return _hdfs.checkpoint_path(path)

    root = collective_fn(ctx, prepare_target)
    state = collective_fn(ctx, lambda: adapter.describe(checkpoint_state, ctx))

    def preflight(objects):
        adapter.prepare_restore(checkpoint_state, objects)
        return adapter.prepare_rank_state

    optimizer_validator = getattr(adapter, "optimizer_validator", None)
    validate_groups = None
    if optimizer_validator is not None:
        validate_groups = optimizer_validator(checkpoint_state, state, ctx)
    elif adapter.optimizer_state is not None:
        validate_groups = partial(
            adapter.prepare_optimizer, checkpoint_state, state, ctx
        )

    snapshot = None

    def manifest_format(selected):
        nonlocal snapshot
        snapshot = desc._ManifestSnapshot(selected, core._component_names(state))
        if not snapshot.has_storage_view:
            description, _ = snapshot.read()
            core._validate_payload_backend(description.manifest, backend)
        return snapshot.format

    with ExitStack() as stack:
        (local, options) = _unwrap(
            core._read_agreement(
                stack,
                root,
                state,
                ctx,
                lambda local: _load_agreement_options(
                    local,
                    state,
                    preflight,
                    validate_groups,
                    common_only,
                    data_accessor is not None,
                    allow_native_formats=allow_native_formats,
                    manifest_format=manifest_format,
                ),
                latest=True,
                allow_native_formats=allow_native_formats,
            )
        )
        path = local / options.get("generation", "")
        fmt = options["dispatch"]
        if fmt == "hf":
            result = hf._load_agreed(
                path,
                state,
                ctx,
                preflight=preflight,
                validate_groups=validate_groups,
                optional_rank_state=common_only,
            )
        elif fmt == "dcp":
            from . import dcp

            result = dcp._load_agreed(
                path,
                state,
                ctx,
                options["format"],
                manifest=snapshot,
                preflight=preflight,
                validate_groups=validate_groups,
            )
        else:
            result = core._load_agreed(
                path,
                state,
                ctx,
                manifest=snapshot,
                preflight=preflight,
                validate_groups=validate_groups,
                optional_rank_state=common_only,
            )
    _unwrap(result)
    collective_fn(ctx, lambda: finish_fn(state))
    collective_fn(ctx, lambda: adapter.restore(checkpoint_state, state))
