"""Collective, framework-neutral checkpoint save, load, and inspection."""

import logging
import os
import shutil
import tempfile
from bisect import bisect_right
from uuid import uuid4
from contextlib import ExitStack
from dataclasses import replace
from functools import cache
from hashlib import sha256
from heapq import heapify, heapreplace
from pathlib import Path
from typing import Any, Callable

from gdtensor import Result
from gdtensor.builder import (
    ComputeDTensorsView,
    DTensorTable,
    Err,
    GDTensorIOError,
    Ok,
    Shard,
    StridedShard,
    global_tensor_meta_of,
)
from gdtensor.io import (
    validate_single_writer_save,
    rank_load,
    prepare_rank_load,
    rank_save,
)
from gdtensor.session import StorageSaveSession
from gdtensor_conn._geometry import _mesh, naive_of, owned_axes, owned_intervals

from . import _hdfs, desc
from ._megatron_writers import balanced_save_view
from ._storage_spec import layout_paths
from ._transaction import PREFLIGHT, DirectoryTransaction
from .backend import SafeTensorsBackend, _raise_io_interrupt
from .policy import PerRankPolicy
from .state import RankContext

_LOG = logging.getLogger(__name__)


class _Failure(Exception):
    def __init__(self, error):
        self.error = error
        super().__init__(error.msg)


class _LoadValidationError(GDTensorIOError):
    def __init__(self, cause: Exception):
        super().__init__(operation="validate load", msg=str(cause))
        self.cause = cause


def _require(result):
    if type(result) is Err:
        raise _Failure(result.value)
    return result.value


def _error(operation, exc):
    if isinstance(exc, _Failure):
        return Err(exc.error)
    return Err(GDTensorIOError(operation=operation, msg=str(exc)))


def _collective(ctx, operation, action: Callable[[], Any]) -> Result[Any]:
    interrupt = None
    try:
        value = action()
        result = value if type(value) in (Ok, Err) else Ok(value)
    except BaseException as exc:
        result = _error(operation, exc)
        if not isinstance(exc, Exception):
            interrupt = exc
    succeeded = type(result) is Ok
    if ctx.coordinator is not None:
        succeeded = ctx.coordinator.vote(succeeded)
    if interrupt is not None:
        raise interrupt
    if not succeeded and type(result) is Ok:
        return _error(
            operation, RuntimeError(f"another rank failed during {operation}")
        )
    return result


def _collective_choice(ctx, operation, action, choices):
    selected = _collective(ctx, operation, action)
    if type(selected) is Err:
        return selected
    return _agree_choice(ctx, operation, selected.value, choices)


def _agree_choice(ctx, operation, selected, choices):
    # Dispatch choices are fixed enums with at most four entries.
    if ctx.coordinator is None:
        return Ok(selected)
    for choice in choices:
        if ctx.coordinator.vote(selected == choice):
            return Ok(selected)
    return _error(operation, ValueError(f"ranks disagree on {operation}"))


def _validate_context(ctx):
    if ctx.world_size < 1 or not 0 <= ctx.rank < ctx.world_size:
        raise ValueError("invalid rank or world_size")
    if ctx.world_size > 1 and ctx.coordinator is None:
        raise ValueError("multiple ranks require a coordinator")


def _validate_state(state, *, rank_state=None):
    rank_state = state.rank_state if rank_state is None else rank_state
    names = [component.name for component in state.components]
    if len(set(names)) != len(names):
        raise ValueError("duplicate component name")
    for name in names + list(rank_state):
        desc._safe_relative(name)
    for name, data in rank_state.items():
        if not isinstance(data, bytes):
            raise TypeError(f"rank_state {name} must contain bytes")


_AGREEMENT = "checkpoint rank agreement"
_DIGEST_BYTES = 8


def _agreement_error(message):
    return _error(_AGREEMENT, ValueError(message))


def _component_names(state):
    return tuple(component.name for component in state.components)


def _digest_agrees(ctx, coordinator, digest):
    agree = getattr(coordinator, "agree_digest", None)
    if agree is not None:
        return agree(digest)
    # Vote-only coordinators reconstruct rank zero's digest, then compare.
    value = int.from_bytes(digest, "big")
    reference = 0
    for bit in range(len(digest) * 8):
        mask = 1 << bit
        if coordinator.vote(ctx.rank != 0 or bool(value & mask)):
            reference |= mask
    return coordinator.vote(value == reference)


def _agree(ctx, prepare):
    def describe():
        value, fields = prepare()
        canonical = desc.json_bytes(fields)
        digest = sha256(canonical).digest()[:_DIGEST_BYTES]
        diagnostic = canonical.decode() if _LOG.isEnabledFor(logging.DEBUG) else None
        return value, tuple(fields), diagnostic, digest

    prepared = _collective(ctx, _AGREEMENT, describe)
    if type(prepared) is Err:
        return prepared
    assert prepared.value is not None
    value, fields, diagnostic, digest = prepared.value
    coordinator = ctx.coordinator
    if coordinator is None:
        return Ok(value)
    if _digest_agrees(ctx, coordinator, digest):
        return Ok(value)
    _LOG.debug("Checkpoint agreement rank %s: %s", ctx.rank, diagnostic)
    return _agreement_error(f"ranks disagree on {', '.join(fields)}")


def _backend_format(backend):
    return getattr(backend, "format", "safetensors")


def _load_options(fmt, preflight, validate_groups, *, optional=False, **options):
    return {
        "format": fmt,
        "preflight": preflight is not None,
        "validate_optimizer_groups": validate_groups is not None,
        "optional_rank_state": bool(optional),
        **options,
    }


def _agree_load(state, ctx, format_options):
    def prepare():
        _validate_context(ctx)
        options = format_options()
        return options, {
            "world size": ctx.world_size,
            "requested checkpoint component sequence": _component_names(state),
            "rank_state keys": sorted(state.rank_state),
            "format options": options,
        }

    return _agree(ctx, prepare)


def _read_agreement(
    stack, path, state, ctx, options_for, *, latest=False, allow_native_formats=True
):
    local = None

    def options():
        nonlocal local
        local, identity = _hdfs.localize(
            path,
            stack,
            latest=latest,
            selective=True,
            allow_native_formats=allow_native_formats,
        )
        return {**options_for(local), **identity}

    agreed = _agree_load(state, ctx, options)
    if type(agreed) is Err:
        return agreed
    assert agreed.value is not None
    return Ok((local, agreed.value))


def _compute_view(component, tensor_ids=None):
    table = component.table
    if tensor_ids is not None:
        entries = {named.global_tensor_id: named for named in table.named_d_tensors}
        table = DTensorTable([entries[key] for key in tensor_ids])
    tensor_ids = [named.global_tensor_id for named in table.named_d_tensors]
    getattr(component.accessor, "_gdcp_prepare_order", lambda _ids: None)(tensor_ids)
    return ComputeDTensorsView(tensor_ids, table, component.accessor)


def _save_compute_view(component, balance_writers, ctx, storage_table):
    compute = _compute_view(component)
    _require(compute.check_constraints())
    if balance_writers:
        projected = balanced_save_view(compute, ctx.world_size, storage_table)
        if projected is not compute:
            _require(projected.check_constraints())
        return projected
    return compute


def _prepare_save(path, state, agreement, policy, backend):
    ctx = agreement.ctx
    policy = PerRankPolicy() if policy is None else policy
    backend = SafeTensorsBackend() if backend is None else backend
    prepared = []
    for component in state.components:
        table, layout = policy.plan(component, ctx.world_size)
        compute = _save_compute_view(component, agreement.balance_writers, ctx, table)
        agreement.observe()
        storage = backend.open(
            Path(path) / component.name, table, layout, ctx.coordinator
        )
        agreement.observe()
        _require(storage.check_constraints())
        agreement.check_file_writers(compute, storage)
        prepared.append((component, compute, storage))
    return prepared


def _initialize_save(path, state, ctx, rank_state):
    if ctx.rank != 0:
        return
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    desc.atomic_write(root / desc.PENDING_NAME, b"GDCP save in progress\n")
    names = [component.name for component in state.components] + list(rank_state)
    _initialize_directories(root, names)


def _initialize_directories(root, names):
    # Check the staging filesystem itself for case and Unicode aliases. A
    # distinct directory for each spelling also keeps its rank files distinct.
    seen = {}
    for name in dict.fromkeys(names):
        directory = root / name
        directory.mkdir(exist_ok=True)
        info = directory.stat()
        identity = info.st_dev, info.st_ino
        if identity in seen:
            raise ValueError(
                f"checkpoint directories {seen[identity]!r} and {name!r} alias"
            )
        seen[identity] = name


class _AccessorSaveSession(StorageSaveSession):
    def __init__(self, session, accessor, verify=None):
        self.session = session
        self.verify = verify
        self.accessor = accessor

    def get_file_offset(self, pos):
        return self.session.get_file_offset(pos)

    def init_data_accessor(self):
        return self.session.init_data_accessor()

    def commit(self):
        # Complete accessor collectives before the storage session starts its
        # commit votes. A peer may have reached abort while copying a range.
        try:
            getattr(self.accessor, "_gdcp_drain", lambda: None)()
        except Exception as exc:
            self._abort_after_drain_failure()
            return _error("save drain", exc)
        except BaseException:
            self._abort_after_drain_failure()
            raise
        try:
            self._verify()
        except BaseException:
            self.session.abort()
            raise
        return self.session.commit()

    def _verify(self):
        if self.verify is not None:
            self.verify()

    def _abort_after_drain_failure(self):
        try:
            self.abort()
        except BaseException as exc:
            _LOG.warning("session abort failed after save drain: %s", exc)

    def abort(self):
        try:
            getattr(self.accessor, "_gdcp_abort", lambda: None)()
        finally:
            result = self._abort_storage()
        return result

    def _abort_storage(self):
        try:
            self._verify()
        finally:
            result = self.session.abort()
        return result


def _admit_arm(ctx, accessor):
    """Collectively arm an accessor so a rank-local arm failure never shifts votes."""
    arm = getattr(accessor, "_gdcp_arm", None)
    if arm is None or not getattr(accessor, "_gdcp_needs_arm", lambda: True)():
        return
    error = None
    try:
        arm()
    except BaseException as exc:
        error = exc
    ok = error is None
    if ctx.coordinator is not None:
        ok = ctx.coordinator.vote(ok)
    if ok:
        return
    getattr(accessor, "_gdcp_disarm", lambda: None)()
    if error is not None:
        raise error
    raise RuntimeError("another rank failed to arm checkpoint accessor")


def _rank_save(ctx, compute, storage, verify=None):
    coordinator = ctx.coordinator
    begin_save = storage.begin_save
    accessor = compute.data_accessor
    entered = False

    def begin(view, rank):
        nonlocal entered
        entered = True
        if coordinator is not None and not coordinator.vote(True):
            return _error(
                "save plan", ValueError("another rank failed to plan its save")
            )
        assert begin_save is not None
        # begin_save is collectively agreed by all backends before arming.
        result = begin_save(view, rank)
        if type(result) is Err:
            return result
        raw_session = result.value
        try:
            _admit_arm(ctx, accessor)
        except Exception as exc:
            raw_session.abort()
            return _error("arm save accessor", exc)
        except BaseException:
            raw_session.abort()
            raise
        return Ok(_AccessorSaveSession(raw_session, accessor, verify))

    try:
        assert begin_save is not None
        return rank_save(ctx.rank, compute, replace(storage, begin_save=begin))
    except BaseException:
        getattr(accessor, "_gdcp_abort", lambda: None)()
        raise
    finally:
        # A rank can fail to build or validate its plan before begin_save.
        if not entered and coordinator is not None:
            coordinator.vote(False)


def _save_one(agreement, compute, storage, verify=None):
    ctx = agreement.ctx
    # The connector has no session leader for a completely empty component.
    # Its semantic tensor entries still live in GDCP's manifest.
    has_payload = _collective_choice(
        ctx,
        "component payload presence",
        lambda: bool(storage.physical_layout.tensor_entries),
        (True, False),
    )
    if type(has_payload) is Err:
        return has_payload
    if not has_payload.value:
        if storage.physical_layout.container_format == "distcp":
            # Even without tensor slots, PyTorch needs metadata and an object
            # record for the parameter groups of a pristine optimizer.
            assert storage.begin_save is not None
            return _require(storage.begin_save(storage, ctx.rank)).commit()
        return Ok(None)
    result = _rank_save(ctx, compute, storage, verify)
    if type(result) is Err:
        getattr(compute.data_accessor, "_gdcp_abort", lambda: None)()
    _raise_io_interrupt(storage)
    if type(result) is Ok:
        agreement.observe()
        getattr(compute.data_accessor, "finish", lambda: None)()
    return result


def _save_components(prepared, agreement):
    for component, compute, storage in prepared:
        verify = agreement.verify_model if component.name == "model" else None
        result = agreement.phase(
            f"save {component.name}",
            lambda: _save_one(agreement, compute, storage, verify),
        )
        if type(result) is Err:
            return result
    return Ok(None)


def _rank_state_path(root, name, rank):
    return Path(root) / name / f"{name}_rank_{rank}.pt"


def _save_rank_state(path, rank_state, ctx):
    for name, data in rank_state.items():
        desc.atomic_write(_rank_state_path(path, name, ctx.rank), data)


def _rank_state_inventory(rank_state, ctx):
    return {
        name: {
            "ranks": list(range(ctx.world_size)),
            "pattern": name.replace("{", "{{").replace("}", "}}") + "_rank_{rank}.pt",
        }
        for name in sorted(rank_state)
    }


def _publish(path, state, prepared, ctx, inventory):
    if ctx.rank != 0:
        return
    views, sizes = {}, {}
    for component, _, storage in prepared:
        layout = storage.physical_layout
        views[component.name] = storage.d_tensor_table, layout
        root = Path(path) / component.name
        paths = set(layout.file_paths.values())
        if layout.container_format == "distcp" and (root / "__0_0.distcp").is_file():
            paths.add("__0_0.distcp")
        files = sorted(paths)
        sizes[component.name] = {
            name: (root / name).stat().st_size for name in files
        }
    desc.write_checkpoint_objects(
        Path(path) / desc.OBJECTS_NAME, state, ctx.world_size, inventory, sizes
    )
    desc.write_manifest(path, desc._StreamingManifest(views, None))
    (Path(path) / desc.PENDING_NAME).unlink()


def _planned_rank_files(rank_state, ctx):
    return {
        _rank_state_path(".", name, rank)
        for name in rank_state
        for rank in range(ctx.world_size)
    }


def _planned_files(state, prepared, ctx, rank_state):
    files = {Path(desc.MANIFEST_NAME), Path(desc.PENDING_NAME), Path(desc.OBJECTS_NAME)}
    files.update(Path(component.name) for component in state.components)
    files.update(_planned_rank_files(rank_state, ctx))
    for component, _compute, storage in prepared:
        prefix = Path(component.name)
        layout = storage.physical_layout
        for path in layout.file_paths.values():
            desc._safe_relative(path)
            files.add(prefix / path)
        if layout.container_format == "distcp":
            files.add(prefix / ".metadata")
        elif layout.file_paths:
            files.update(
                prefix / name
                for name in (desc.HF_COMMITTED_NAME, "model.safetensors.index.json")
            )
        if layout.container_format == "distcp" and component.objects:
            files.add(prefix / "__0_0.distcp")
    return files


def _initialize_transaction(transaction, state, prepared, ctx, rank_state):
    planned = _planned_files(state, prepared, ctx, rank_state) if ctx.rank == 0 else ()
    transaction.begin(planned)
    _initialize_save(transaction.stage, state, ctx, rank_state)


def _file_writers(prepared):
    return {
        component.name: {
            path: leader.rank
            for leader, path in storage.physical_layout.file_paths.items()
        }
        for component, _, storage in prepared
    }


def _save_staged(transaction, state, agreement, inventory, policy, backend):
    path = transaction.stage
    ctx, rank_state = agreement.ctx, agreement.rank_state
    prepared = agreement.phase(
        "prepare save", lambda: _prepare_save(path, state, agreement, policy, backend)
    )
    if type(prepared) is Err:
        return prepared
    if agreement.single_writer:
        # A caller-supplied policy can return a different filename-to-rank
        # mapping on each worker even when every local layout looks valid.
        writers = _agree(
            ctx, lambda: (None, {"HDFS file writers": _file_writers(prepared.value)})
        )
        if type(writers) is Err:
            return writers
    initialized = agreement.phase(
        PREFLIGHT,
        lambda: _initialize_transaction(
            transaction, state, prepared.value, ctx, rank_state
        ),
    )
    if type(initialized) is Err:
        return initialized
    result = _save_components(prepared.value, agreement)
    if type(result) is Err:
        return result
    result = agreement.phase(
        "rank state", lambda: _save_rank_state(path, rank_state, ctx)
    )
    if type(result) is Err:
        return result
    return agreement.phase(
        "checkpoint commit",
        lambda: _publish(path, state, prepared.value, ctx, inventory),
    )


def _save_request(path, ctx: RankContext, components, rank_keys, format_options):
    _validate_context(ctx)
    snapshot = replace(ctx)
    keys = tuple(sorted(rank_keys))
    target = _hdfs.checkpoint_path(path)
    if isinstance(target, _hdfs.HdfsPath) and not target.path.name:
        raise ValueError(
            "choose a checkpoint directory below the hdfs:// filesystem root"
        )
    return (snapshot, components, keys), {
        "world size": snapshot.world_size,
        "checkpoint component sequence": components,
        "rank_state keys": keys,
        "resolved checkpoint save target": str(target)
        if isinstance(target, _hdfs.HdfsPath)
        else os.path.realpath(target),
        "format options": format_options(),
    }


def _placement_schema(placement):
    if type(placement) is StridedShard:
        return ("StridedShard", placement.axis, placement.split_factor)
    if type(placement) is Shard:
        return ("Shard", placement.axis)
    return (type(placement).__name__,)


def _tensor_schema(state):
    # Record each distinct rank grid once, even for thousands of model tensors.
    meshes = {}

    @cache
    def mesh_index(mesh):
        cells = _mesh(mesh)
        grid = (cells.shape, tuple(cells.ravel().tolist()))
        return meshes.setdefault(grid, len(meshes))

    def describe(named, logical_shapes):
        tensor = naive_of(named)
        meta = tensor.global_tensor_meta
        shape = global_tensor_meta_of(named).global_shape
        return {
            "id": named.global_tensor_id,
            "aliases": sorted(named.alias),
            "shape": meta.global_shape,
            "view": shape,
            "logical_shape": logical_shapes.get(named.global_tensor_id, shape),
            "dtype": meta.dtype,
            "itemsize": meta.itemsize,
            "placements": [_placement_schema(p) for p in tensor.placements],
            "mesh": mesh_index(tensor.mesh),
        }

    # Hash bounded batches in row order instead of retaining a second full
    # tensor table and its indented JSON until the collective starts.
    digests = []
    for component in state.components:
        rows = component.table.named_d_tensors
        digest = sha256()
        for start in range(0, len(rows), 1024):
            batch = [
                describe(row, component.logical_shapes)
                for row in rows[start : start + 1024]
            ]
            digest.update(desc.compact_json_bytes(batch))
        digests.append(digest.hexdigest())
    return {"components": digests, "meshes": list(meshes)}


def _prepare_save_agreement(path, state, ctx, format_options):
    rank_state, components = dict(state.rank_state), _component_names(state)
    _validate_state(state, rank_state=rank_state)
    (snapshot, _, _), fields = _save_request(
        path, ctx, components, rank_state, format_options
    )
    agreement = _SaveAgreement(path, state, ctx, snapshot, rank_state, components)
    fields.update(agreement.writer_fields())
    return agreement, fields


def _validate_rank_state_inventory(path, inventory):
    for name, info in inventory.items():
        _declared_rank_files(path, name, info)


class _SaveAgreement:
    def __init__(self, path, state, context, ctx, rank_state, components):
        self.verify_model: Callable[[], None] | None = None
        self.single_writer = (
            isinstance(_hdfs.checkpoint_path(path), _hdfs.HdfsPath)
            and ctx.world_size > 1
        )
        self.balance_writers = state.framework == "megatron" and not self.single_writer
        self.state = state
        self.context = context
        self.ctx = ctx
        self.rank_state = rank_state
        self.components = components
        self.configuration_changed = False
        self.keys_changed = False
        self.components_changed = False

    def writer_fields(self):
        return {
            "balanced writer policy": self.balance_writers,
            "framework": self.state.framework,
            "ordered tensor schema": _tensor_schema(self.state),
        }

    def check_file_writers(self, compute, storage):
        if not self.single_writer:
            return
        result = validate_single_writer_save(self.ctx.rank, compute, storage)
        if type(result) is Err:
            raise ValueError(f"HDFS requires one writer per file: {result.value.msg}")
        layout = storage.physical_layout
        # Native DCP also opens its reserved object file on rank zero.
        if layout.container_format == "distcp" and any(
            path == "__0_0.distcp" and leader.rank != 0
            for leader, path in layout.file_paths.items()
        ):
            raise ValueError(
                "HDFS requires one writer per file: __0_0.distcp is reserved for rank 0"
            )

    def observe(self):
        # Accessors may run at different times on different ranks. Remember
        # changes locally until all ranks reach the next common phase boundary.
        self.configuration_changed |= (self.ctx.rank, self.ctx.world_size) != (
            self.context.rank,
            self.context.world_size,
        )
        self.keys_changed |= self.rank_state.keys() != self.state.rank_state.keys()
        self.components_changed |= self.components != _component_names(self.state)

    def check(self):
        observed = _collective(self.ctx, "check save agreement", self.observe)
        if type(observed) is Err:
            return observed
        coordinator = self.ctx.coordinator
        same_configuration = not self.configuration_changed
        same_keys = not self.keys_changed
        unchanged = same_configuration and same_keys and not self.components_changed
        if coordinator is not None:
            unchanged = coordinator.vote(unchanged)
        if unchanged:
            return Ok(None)
        if coordinator is not None:
            same_configuration = coordinator.vote(same_configuration)
        if not same_configuration:
            return _agreement_error("rank configuration changed during save")
        if coordinator is not None:
            same_keys = coordinator.vote(same_keys)
        name = "checkpoint component sequence" if same_keys else "rank_state keys"
        return _agreement_error(f"{name} changed during save")

    def phase(self, operation, action):
        try:
            result = _collective(self.ctx, operation, action)
        finally:
            checked = self.check()
        return checked if type(checked) is Err else result


def _agree_save(path, state, context, format_options):
    return _agree(
        context, lambda: _prepare_save_agreement(path, state, context, format_options)
    )


def _transactional_save(path, agreement, action):
    target = _hdfs.checkpoint_path(path)
    if isinstance(target, _hdfs.HdfsPath):
        return _hdfs_save(target, agreement, action)
    return _local_transaction(target, agreement, action)


def _hdfs_save(target, agreement, action):
    ctx = agreement.ctx

    # All writers must see the same private POSIX transaction directory.
    # Only rank zero generates its name. Independent saves never share it.
    def prepare():
        base = Path(os.environ.get("GDCP_HDFS_STAGING_DIR") or tempfile.gettempdir())
        client = _hdfs._client(target) if ctx.rank == 0 else None
        return base, uuid4().int if ctx.rank == 0 else 0, client

    prepared = _collective(ctx, "prepare HDFS staging", prepare)
    if type(prepared) is Err:
        return prepared
    assert prepared.value is not None
    base, token, client = prepared.value
    if ctx.coordinator is not None:
        token = sum(
            1 << bit
            for bit in range(128)
            if ctx.coordinator.vote(ctx.rank != 0 or bool(token & (1 << bit)))
        )
    work = base / f".gdcp-hdfs-{token:032x}"
    local = work / "checkpoint"

    def create(stack):
        if ctx.rank == 0:
            work.mkdir(mode=0o700)
            stack.callback(_remove_hdfs_stage, work)

    def visible():
        if not work.is_dir():
            raise ValueError(
                "GDCP_HDFS_STAGING_DIR must be visible to every saving rank"
            )

    with ExitStack() as stack:
        made = _collective(ctx, "create HDFS staging", lambda: create(stack))
        if type(made) is Err:
            return made

        checked = _collective(ctx, "check shared HDFS staging", visible)
        if type(checked) is Err:
            return checked
        result = _local_transaction(local, agreement, action)
        if type(result) is Err:
            return result
        return _collective(
            ctx,
            "publish HDFS checkpoint",
            lambda: _hdfs.publish(client, target, local) if ctx.rank == 0 else None,
        )


def _remove_hdfs_stage(work):
    try:
        shutil.rmtree(work)
    except OSError:
        _LOG.warning(
            "Could not remove local HDFS staging directory %s", work, exc_info=True
        )


def _local_transaction(path, agreement, action):
    ctx, rank_state = agreement.ctx, agreement.rank_state
    inventory = agreement.phase(
        "prepare rank state inventory",
        lambda: _rank_state_inventory(rank_state, ctx),
    )
    if type(inventory) is Err:
        return inventory
    created = agreement.phase(
        "prepare transaction", lambda: DirectoryTransaction(path, ctx.rank)
    )
    if type(created) is Err:
        return created
    transaction = created.value
    assert transaction is not None
    try:
        result = action(transaction, agreement, inventory.value)
        if type(result) is Ok:
            result = agreement.phase(
                "validate rank state inventory",
                lambda: _validate_rank_state_inventory(
                    transaction.stage, inventory.value
                ),
            )
        if type(result) is Ok:
            result = _collective(ctx, "checkpoint publish", transaction.publish)
    except BaseException as exc:
        _collective(ctx, "checkpoint rollback", transaction.rollback)
        if not isinstance(exc, Exception):
            raise
        return _error("checkpoint transaction", exc)
    else:
        if type(result) is Err:
            rollback = _collective(ctx, "checkpoint rollback", transaction.rollback)
            result = rollback if type(rollback) is Err else result
        else:
            transaction.accept()
    finally:
        closed = _collective(ctx, "checkpoint recovery", transaction.close)
    return closed if type(result) is Ok else result


def save(path, state, ctx, *, policy=None, backend=None) -> Result[None]:
    """Save to a sibling, then publish collectively without damaging the old save."""
    agreed = _agree_save(path, state, ctx, lambda: {"format": _backend_format(backend)})
    if type(agreed) is Err:
        return agreed
    return _save_agreed(path, agreed.value, policy=policy, backend=backend)


def _save_agreed(path, agreement, *, policy=None, backend=None):
    return _transactional_save(
        path,
        agreement,
        lambda transaction, agreement, inventory: _save_staged(
            transaction, agreement.state, agreement, inventory, policy, backend
        ),
    )


def _require_not_pending(path):
    if (desc.checkpoint_path(path) / desc.PENDING_NAME).exists():
        raise ValueError("GDCP checkpoint is incomplete: save is pending")


def inspect(path) -> Result[desc.CheckpointDesc]:
    """Read the checkpoint JSON metadata without opening tensor payloads."""
    try:
        with ExitStack() as stack:
            local, _ = _hdfs.localize(path, stack, manifest_only=True)
            _require_not_pending(local)
            return Ok(desc.read_manifest(local))
    except Exception as exc:
        return _error("inspect", exc)


def _strict_tensors(component, table, logical_shapes, strict):
    actual = {
        named.global_tensor_id: named for named in component.table.named_d_tensors
    }
    expected = {row.global_tensor_id: row for row in table.named_d_tensors}
    missing = actual.keys() - expected.keys()
    unexpected = expected.keys() - actual.keys()
    if missing:
        raise ValueError(f"{component.name}: missing key {sorted(missing)[0]}")
    if strict and unexpected:
        raise ValueError(f"{component.name}: unexpected key {sorted(unexpected)[0]}")
    for tensor_id, named in actual.items():
        _strict_tensor(component, tensor_id, named, expected[tensor_id], logical_shapes)


def _strict_tensor(component, tensor_id, named, saved, logical_shapes):
    expected = global_tensor_meta_of(saved)
    meta = global_tensor_meta_of(named)
    logical = component.logical_shapes.get(tensor_id, list(meta.global_shape))
    if meta.global_shape != expected.global_shape or logical != logical_shapes.get(
        tensor_id, expected.global_shape
    ):
        hint = component.shape_hints.get(tensor_id)
        if (
            hint
            and logical
            and expected.global_shape
            and logical[0] != expected.global_shape[0]
        ):
            raise _Failure(_LoadValidationError(ValueError(f"{tensor_id}: {hint}")))
        raise ValueError(f"{component.name}: shape mismatch for {tensor_id}")
    if meta.dtype != expected.dtype or meta.itemsize != expected.itemsize:
        raise ValueError(f"{component.name}: dtype mismatch for {tensor_id}")
    if sorted(named.alias) != sorted(saved.alias):
        raise _Failure(
            _LoadValidationError(
                ValueError(
                    f"{component.name}: tied parameter aliases differ for {tensor_id}"
                )
            )
        )


def _load_objects(component, description, table, validate_groups, strict):
    objects = description.component_objects.get(component.name, {})
    if validate_groups is not None:
        tensors = {}
        logical = description.logical_shapes.get(component.name, {})
        for row in table.named_d_tensors:
            meta = global_tensor_meta_of(row)
            key = row.global_tensor_id
            tensors[key] = {
                "shape": logical.get(key, meta.global_shape),
                "dtype": meta.dtype,
            }
        updated = _validate_load_call(
            lambda: validate_groups(
                objects.get("param_groups"),
                objects.keys() | tensors.keys(),
                objects,
                tensors,
            )
        )
        if updated is not None:
            component = updated
    missing = component.objects.keys() - objects.keys()
    unexpected = objects.keys() - component.objects.keys()
    if missing or (strict and unexpected):
        key = sorted(missing or unexpected)[0]
        raise ValueError(f"{component.name}: objects key mismatch for {key}")
    return component, objects


def _prepare_load(path, state, ctx, backend, strict, validate_groups, manifest=None):
    backend = SafeTensorsBackend() if backend is None else backend
    _validate_context(ctx)
    _validate_state(state)
    if strict is not True:
        raise NotImplementedError(
            "strict=False is not supported; v1 requires strict=True"
        )
    _require_not_pending(path)
    if manifest is None:
        rebuilt = dict.fromkeys(component.name for component in state.components)
        description = desc.read_manifest(path, _rebuilt_components=rebuilt)
    else:
        description, rebuilt = manifest.take(path)
    prepared = []
    for component in state.components:
        layout_pair = rebuilt[component.name]
        if layout_pair is None:
            raise ValueError(f"missing component {component.name}")
        table, layout = layout_pair
        component, objects = _load_objects(
            component,
            description,
            table,
            validate_groups if component.name == "optimizer" else None,
            strict,
        )
        _strict_tensors(
            component, table, description.logical_shapes.get(component.name, {}), strict
        )
        prepared.append(
            _prepare_load_component(
                path,
                component,
                ctx,
                backend,
                objects,
                table,
                layout,
                description.file_bytes.get(component.name, {}),
                packed_sizes=(
                    description.file_bytes.get(component.name)
                    if description.manifest.get("gdcp_version") == 2
                    else None
                ),
            )
        )
    return prepared, (description.rank_state, description.world_size)


def _prepare_load_component(
    path, component, ctx, backend, objects, table, layout, sizes, *, packed_sizes=None
):
    compute = _compute_view(component)
    _require(compute.check_constraints())
    root = Path(path) / component.name
    for name, size in sizes.items():
        if _hdfs.file_size(root / name) != size:
            raise ValueError(f"{component.name}: file size mismatch for {name}")
    if _hdfs.cache_for(root) is not None:
        metadata = (
            ".metadata"
            if layout.container_format == "distcp"
            else desc.HF_COMMITTED_NAME
        )
        if _hdfs.is_file(root / metadata):
            _hdfs.local_file(root / metadata)
    if (
        type(backend) is SafeTensorsBackend
        and packed_sizes is not None
        and _hdfs.cache_for(root) is None
    ):
        storage = backend.open(
            root, table, layout, ctx.coordinator, packed_sizes=packed_sizes
        )
    else:
        storage = backend.open(root, table, layout, ctx.coordinator)
    _require(storage.check_constraints())
    # The copy planner requires matching row order in both tables.
    if compute.tensor_ids != storage.tensor_ids:
        compute = _compute_view(component, storage.tensor_ids)
    return component, compute, storage, objects


def _load_rank_state(path, state, inventory, ctx, *, saved_world=None, optional=False):
    files = {
        name: _declared_rank_files(path, name, info) for name, info in inventory.items()
    }
    loaded = {}
    for name in state.rank_state:
        ranks = files.get(name)
        if ranks is None and optional:
            continue
        if ranks is None:
            raise ValueError(f"missing rank state {name}")
        world = saved_world if saved_world is not None else max(ranks, default=-1) + 1
        loaded[name] = _load_rank_blob(name, ranks, ctx.rank, world)
    return loaded


def _declared_rank_files(path, name, info):
    desc._safe_relative(name)
    files = {}
    for rank in info["ranks"]:
        filename = info["pattern"].format(rank=rank)
        desc._safe_relative(filename)
        file = Path(path) / name / filename
        if not _hdfs.is_file(file):
            raise FileNotFoundError(f"missing declared rank state file {file}")
        files[rank] = file
    return files


def _load_rank_blob(name, files, rank, saved_world):
    if rank in files:
        return _hdfs.local_file(files[rank]).read_bytes()
    if rank < saved_world or 0 not in files:
        raise ValueError(f"rank state {name} has no declaration for rank {rank}")
    _LOG.warning("%s rank %d is absent; loading rank 0's state", name, rank)
    return _hdfs.local_file(files[0]).read_bytes()


def _load_one(ctx, compute, storage, prepared):
    if not storage.physical_layout.tensor_entries:
        return Ok(None)
    accessor = compute.data_accessor
    abort = getattr(accessor, "_gdcp_abort", lambda: None)
    take_validation_error = getattr(
        accessor, "_gdcp_take_validation_error", lambda: None
    )
    try:
        _admit_arm(ctx, accessor)
        result = rank_load(ctx.rank, compute, storage, prepared=prepared)
        _raise_io_interrupt(storage)
        if type(result) is Ok:
            getattr(accessor, "_gdcp_drain", lambda: None)()
            getattr(accessor, "finish", lambda: None)()
    except BaseException as exc:
        abort()
        if (
            isinstance(exc, Exception)
            and (error := take_validation_error()) is not None
        ):
            raise _Failure(_LoadValidationError(error)) from exc
        raise
    if type(result) is Err:
        abort()
        if (error := take_validation_error()) is not None:
            raise _Failure(_LoadValidationError(error))
    return result


def _load_positions(compute, storage, session, rank, filenames):
    """Select saved slots intersecting the validated plan's target ownership."""
    needed = set(filenames)
    index = getattr(session, "index", None)
    if index is None:
        # Third-party session implementations need not expose a payload index.
        layout = storage.physical_layout
        paths = layout_paths(layout)
        return [
            pos
            for pos, group in layout.tensor_entries.items()
            if paths[id(group)] in needed
        ]
    names = {}
    for named in compute.d_tensor_table.named_d_tensors:
        names.setdefault(named.global_tensor_id, named)
    axes_cache, iv_cache, positions = {}, {}, []
    for path in sorted(needed):
        file = index.files.get(path)
        if file is None:
            continue
        for slot in file.slots:
            pos = slot.pos
            named = names.get(pos.tensor_id)
            if named is None:
                raise ValueError(f"{pos.tensor_id}: saved slot has no target tensor")
            if _tensor_slot_intersects(named, rank, slot, axes_cache, iv_cache):
                positions.append(pos)
    return positions


def _slot_box_parts(box):
    if isinstance(box, tuple):
        return box
    return box.shape, box.lo, box.hi


def _axes_intersect_box(axes, lo, hi):
    return all(
        any(a < b_hi and b_lo < b for a, b in runs)
        for runs, b_lo, b_hi in zip(axes, lo, hi)
    )


def _tensor_slot_intersects(named, rank, slot, axes_cache, iv_cache):
    tid = named.global_tensor_id
    entry = axes_cache.get(tid)
    if entry is None:
        axes = owned_axes(named, "compute", rank)
        shape = tuple(naive_of(named).global_tensor_meta.global_shape)
        empty = axes is None or any(not runs for runs in axes)
        entry = axes_cache[tid] = (shape, None if empty else axes)
    shape, axes = entry
    if axes is None:
        return False
    if slot.box is not None:
        box_shape, lo, hi = _slot_box_parts(slot.box)
        if box_shape == shape:
            return _axes_intersect_box(axes, lo, hi)
    local = iv_cache.get(tid)
    if local is None:
        local = iv_cache[tid] = owned_intervals(named, "compute", rank)
    return _slot_intersects(local, slot.intervals)


def _slot_intersects(local, intervals):
    # Search sorted ends instead of rescanning fragmented StridedShard runs
    # for every saved storage column.
    ends = local[:, 1]
    for left, right in intervals:
        first = bisect_right(ends, left)
        if first < len(local) and local[first, 0] < right:
            return True
    return False


def _validation_files(files, world_size):
    """Keep leaders where possible, balancing file counts to within one."""
    groups = [[] for _ in range(world_size)]
    base, extra = divmod(len(files), world_size)
    pending = []
    for path in sorted(files):
        rank = files[path].leader.rank
        if 0 <= rank < world_size:
            count = len(groups[rank])
            if count < base or (count == base and extra):
                groups[rank].append(path)
                if count == base:
                    extra -= 1
                continue
        pending.append(path)
    if pending:
        loads = [(len(group), rank) for rank, group in enumerate(groups)]
        heapify(loads)
        for path in pending:
            count, rank = loads[0]
            groups[rank].append(path)
            heapreplace(loads, (count + 1, rank))
    return groups


def _prepare_load_view(ctx, compute, storage, stack, root):
    filenames, prepared = _require(prepare_rank_load(ctx.rank, compute, storage))
    cache = _hdfs.cache_for(root)
    if cache is not None:
        for filename in filenames:
            cache.fetch_payload(root, filename)
    if not storage.physical_layout.tensor_entries:
        return storage, prepared
    assert storage.begin_load is not None
    session = _require(storage.begin_load(storage, ctx.rank))
    unused = session

    def close_unused():
        if unused is not None:
            _require(unused.finish())

    def begin_load(view, rank):
        nonlocal unused
        unused = None
        return Ok(session)

    stack.callback(close_unused)
    entries = storage.physical_layout.tensor_entries
    index = getattr(session, "index", None)
    local = (
        prepared.storage_positions()
        if prepared is not None and index is not None
        else None
    )
    if local is None:
        local = (
            list(entries)
            if cache is None and index is None
            else _load_positions(compute, storage, session, ctx.rank, filenames)
        )
    if getattr(session, "packed_sizes", None) is not None:
        if not index.per_rank or len(index.slots) != len(entries):
            raise ValueError("packed index does not cover the storage layout")
        assigned = _validation_files(index.files, ctx.world_size)[ctx.rank]
        session.admit_packed(assigned, local)
        return replace(storage, begin_load=begin_load), prepared
    # The enclosing vote admits all files before any rank writes. HDFS
    # stays selective, and only local offsets survive the preflight.
    if cache is not None or index is None:
        positions = local
    elif ctx.world_size == 1:
        positions = list(entries)
    else:
        if len(index.slots) != len(entries):
            raise ValueError("payload index does not cover the storage layout")
        assigned = _validation_files(index.files, ctx.world_size)[ctx.rank]
        seen = set(local)
        positions = local + [
            slot.pos
            for path in assigned
            for slot in index.files[path].slots
            if slot.pos not in seen
        ]
    getattr(session, "_prepare_offsets", lambda positions: None)(positions)
    for pos in positions:
        _require(session.get_file_offset(pos))
    getattr(session, "_finish_preflight", lambda positions: None)(local)
    return replace(storage, begin_load=begin_load), prepared


def _load_payloads(views, ctx, load_rank_state, *, preflight=None, validate=None):
    prepare_rank_state = None
    if preflight is not None:
        checked = _collective(
            ctx, "validate load objects", lambda: _validate_load_call(preflight)
        )
        if type(checked) is Err:
            return checked
        prepare_rank_state = checked.value
    rank_state = _collective(ctx, "load rank state", load_rank_state)
    if type(rank_state) is Err:
        return rank_state

    def validate_payloads():
        if prepare_rank_state is not None:
            prepare_rank_state(rank_state.value)
        if validate is not None:
            validate()

    stack = ExitStack()
    try:
        checked = _collective(
            ctx,
            "validate load",
            lambda: _validate_load(views, ctx, validate_payloads, stack),
        )
        result = (
            checked if type(checked) is Err else _copy_load_payloads(checked.value, ctx)
        )
    finally:
        closed = _collective(ctx, "close load", stack.close)
    if type(result) is Err:
        return result
    return closed if type(closed) is Err else rank_state


def _validate_load_call(validate):
    try:
        return validate()
    except Exception as exc:
        raise _Failure(_LoadValidationError(exc)) from exc


def _validate_load(views, ctx, validate, stack):
    _validate_load_call(validate)
    return [
        (name, compute, _prepare_load_view(ctx, compute, storage, stack, root))
        for name, compute, storage, root in views
    ]


def _copy_load_payloads(views, ctx):
    for name, compute, (storage, prepared) in views:
        result = _collective(
            ctx, f"load {name}", lambda: _load_one(ctx, compute, storage, prepared)
        )
        if type(result) is Err:
            return result
    return Ok(None)


def _load_components(prepared, ctx, state, load_rank_state, preflight, *, root=None):
    views = [
        (
            component.name,
            compute,
            storage,
            Path(root) / component.name if root is not None else None,
        )
        for component, compute, storage, _ in prepared
    ]
    objects = {component.name: objects for component, _, _, objects in prepared}

    result = _load_payloads(
        views,
        ctx,
        load_rank_state,
        preflight=(lambda: preflight(objects)) if preflight is not None else None,
    )
    if type(result) is Err:
        return result

    def restore():
        _restore_objects(prepared)
        state.rank_state.update(result.value)

    return _collective(ctx, "restore objects", restore)


def _restore_objects(prepared):
    for component, _, _, objects in prepared:
        component.objects.clear()
        component.objects.update(objects)


def load(
    path,
    state,
    ctx,
    *,
    backend=None,
    strict=True,
    _preflight=None,
    _validate_groups=None,
    _optional_rank_state=False,
) -> Result[None]:
    """Restore requested components after all strict metadata checks pass."""
    with ExitStack() as stack:
        agreed = _read_agreement(
            stack,
            path,
            state,
            ctx,
            lambda local: _load_options(
                _backend_format(backend),
                _preflight,
                _validate_groups,
                optional=_optional_rank_state,
                strict=strict is True,
            ),
        )
        if type(agreed) is Err:
            return agreed
        assert agreed.value is not None
        local, _ = agreed.value
        return _load_agreed(
            local,
            state,
            ctx,
            backend=backend,
            strict=strict,
            preflight=_preflight,
            validate_groups=_validate_groups,
            optional_rank_state=_optional_rank_state,
        )


def _load_agreed(
    path,
    state,
    ctx,
    *,
    backend=None,
    strict=True,
    preflight=None,
    validate_groups=None,
    optional_rank_state=False,
    manifest=None,
):
    prepared = _collective(
        ctx,
        "prepare load",
        lambda: _prepare_load(
            path, state, ctx, backend, strict, validate_groups, manifest
        ),
    )
    if type(prepared) is Err:
        return prepared
    assert prepared.value is not None
    components, (inventory, saved_world) = prepared.value
    del prepared

    def load_rank_state():
        return _load_rank_state(
            path,
            state,
            inventory,
            ctx,
            saved_world=saved_world,
            optional=optional_rank_state,
        )

    return _load_components(
        components, ctx, state, load_rank_state, preflight, root=path
    )
