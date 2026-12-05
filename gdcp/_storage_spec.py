"""Lossless JSON representation of the tensor table and physical layout."""

from dataclasses import asdict
from math import prod
from pathlib import Path, PureWindowsPath

import numpy as np

from gdtensor.builder import (
    ArrangedMesh,
    DTensorTable,
    DisjointStorageMeshList,
    Err,
    GlobalTensorMeta,
    LiteralMesh,
    NaiveDTensor,
    NamedDTensor,
    Partial,
    PhysicalLayoutTable,
    Replicate,
    ReshapedDTensor,
    ReshapedMesh,
    Shard,
    Slice,
    SlicedMesh,
    SlotOuterProductMesh,
    TensorComponentPos,
)
from gdtensor.tag import ConstantOne, TensorCount, WorldSize
from gdtensor_conn._geometry import naive_of
from gdtensor_conn._runs import axis_runs_of


def fields(value, *names):
    if type(value) is not dict or value.keys() != set(names):
        raise ValueError(
            f"expected checkpoint fields {names}, got {list(value) if isinstance(value, dict) else type(value).__name__}"
        )
    return value


def array(value):
    if type(value) is not list:
        raise ValueError("expected a checkpoint array")
    return value


def integer(value, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"invalid checkpoint integer {value!r}")
    return value


def shape(value):
    return [integer(dim, 0) for dim in array(value)]


def _text(value):
    if type(value) is not str or not value:
        raise ValueError("expected a nonempty checkpoint string")
    return value


def safe_relative(name):
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or PureWindowsPath(name).name != name
        or "\x00" in name
        or name in ("", ".", "..")
    ):
        raise ValueError(f"invalid checkpoint filename {name!r}")


def _branch(value, *tags):
    if type(value) is not dict or len(value) != 1 or next(iter(value)) not in tags:
        raise ValueError(f"expected one checkpoint variant from {tags}")
    return next(iter(value.items()))


def _encode_mesh(mesh):
    if isinstance(mesh, ReshapedMesh):
        return {
            "reshaped": {
                "underlying_mesh": _encode_mesh(mesh.underlying_mesh),
                "shape": mesh.shape,
            }
        }
    if isinstance(mesh, SlicedMesh):
        return {
            "sliced": {
                "underlying_mesh": _encode_mesh(mesh.underlying_mesh),
                "slices": [asdict(s) if s is not None else None for s in mesh.slices],
            }
        }
    if not isinstance(mesh, SlotOuterProductMesh):
        raise ValueError(f"unsupported storage mesh {type(mesh).__name__}")
    size = mesh.tensor_slots.size
    size_tag = {ConstantOne: "constant_one", TensorCount: "tensor_count"}[type(size)]
    content = mesh.content_slots
    if isinstance(content, LiteralMesh):
        slots = {
            "literal": {
                "ranks": content.ranks,
                "max": {"world_size": content.max.value},
            }
        }
    else:
        slots = {"arranged": {"size": {"world_size": content.size.value}}}
    return {
        "slot_outer_product": {
            "tensor_slots": {"size": {size_tag: size.value}},
            "content_slots": slots,
        }
    }


def _encode_placement(placement):
    if isinstance(placement, Shard):
        return {"shard": {"axis": placement.axis}}
    tag = {Replicate: "replicate", Partial: "partial"}[type(placement)]
    return {tag: None}


def _encode_naive(tensor):
    return {
        "global_tensor_meta": asdict(tensor.global_tensor_meta),
        "placements": [_encode_placement(p) for p in tensor.placements],
        "mesh": _encode_mesh(tensor.mesh),
    }


def _encode_named(named):
    tensor = named.d_tensor
    if isinstance(tensor, ReshapedDTensor):
        value = {
            "reshaped": {
                "underlying_d_tensor": _encode_naive(tensor.underlying_d_tensor),
                "shape": tensor.shape,
            }
        }
    else:
        value = {"naive": _encode_naive(tensor)}
    return {
        "global_tensor_id": named.global_tensor_id,
        "d_tensor": value,
        "alias": list(named.alias),
    }


def layout_paths(layout):
    """Resolve each distinct physical list once, preserving first equal leader."""
    canonical, paths = {}, {}
    for leader, path in layout.file_paths.items():
        group = layout.tensor_entries.get(leader)
        if group is not None:
            paths[id(group)] = canonical.setdefault(group, path)
    for pos, group in layout.tensor_entries.items():
        if id(group) in paths:
            continue
        try:
            paths[id(group)] = canonical[group]
        except KeyError:
            raise ValueError(f"{pos} list has no file path") from None
    return paths


def _encode_meshes(group):
    return [_encode_mesh(m) for m in group.disjoint_storage_mesh_list]


def describe_component(table, layout):
    rows = table.named_d_tensors
    order = {row.global_tensor_id: i for i, row in enumerate(rows)}
    paths = layout_paths(layout)
    files = {}
    for pos in sorted(
        layout.tensor_entries, key=lambda p: (order[p.tensor_id], p.rank)
    ):
        group = layout.tensor_entries[pos]
        path = paths[id(group)]
        if path not in files:
            safe_relative(path)
            files[path] = {"path": path, "meshes": _encode_meshes(group), "entries": []}
        files[path]["entries"].append(asdict(pos))
    return {
        "d_tensor_table": {"named_d_tensors": [_encode_named(row) for row in rows]},
        "physical_layout": {
            "container_format": layout.container_format,
            "files": list(files.values()),
        },
    }


def _decode_content(value, world):
    tag, node = _branch(value, "arranged", "literal")
    if tag == "arranged":
        bound = fields(node, "size")["size"]
    else:
        bound = fields(node, "ranks", "max")["max"]
    size = integer(fields(bound, "world_size")["world_size"], 1)
    if world is not None and size != world:
        raise ValueError("storage mesh world_size mismatch")
    if tag == "arranged":
        return ArrangedMesh(WorldSize(size)), size
    ranks = [integer(rank, 0) for rank in array(node["ranks"])]
    if not ranks or max(ranks) >= size or len(set(ranks)) != len(ranks):
        raise ValueError("invalid literal storage ranks")
    return LiteralMesh(ranks, WorldSize(size)), size


def _decode_mesh(value, *, single, world):
    """Return the mesh and its dimensions, checking transforms before resolution."""
    tag, node = _branch(value, "slot_outer_product", "reshaped", "sliced")
    if tag == "slot_outer_product":
        fields(node, "tensor_slots", "content_slots")
        size = fields(node["tensor_slots"], "size")["size"]
        key = "constant_one" if single else "tensor_count"
        rows = integer(fields(size, key)[key], 1)
        if single and rows != 1:
            raise ValueError("invalid tensor slot count")
        content, width = _decode_content(node["content_slots"], world)
        slots = ConstantOne(rows) if single else TensorCount(rows)
        return SlotOuterProductMesh(ArrangedMesh(slots), content), (rows, width)
    fields(node, "underlying_mesh", "shape" if tag == "reshaped" else "slices")
    base, dims = _decode_mesh(node["underlying_mesh"], single=single, world=world)
    if tag == "reshaped":
        dims_out = shape(node["shape"])
        if prod(dims_out) != prod(dims):
            raise ValueError("reshape changes mesh size")
        return ReshapedMesh(base, dims_out), dims_out
    slices = array(node["slices"])
    if len(slices) != len(dims):
        raise ValueError("slice count differs from mesh dimensions")
    parts, dims_out = [], []
    for part, dim in zip(slices, dims):
        if part is None:
            parts.append(None)
            dims_out.append(dim)
            continue
        fields(part, "start", "stop", "step")
        if any(
            number is not None and type(number) is not int for number in part.values()
        ):
            raise ValueError("invalid storage slice bound")
        start, stop, step = part["start"], part["stop"], part["step"]
        if any(n is not None and not -dim <= n <= dim for n in (start, stop)):
            raise ValueError("slice outside storage mesh")
        length = len(range(dim)[slice(start, stop, step)])
        if not length:
            raise ValueError("empty storage mesh slice")
        parts.append(Slice(start, stop, step))
        dims_out.append(length)
    return SlicedMesh(base, parts), dims_out


def _decode_placement(value):
    tag, node = _branch(value, "shard", "replicate", "partial")
    if tag == "shard":
        return Shard(integer(fields(node, "axis")["axis"], 0))
    if node is not None:
        raise ValueError(f"{tag} requires null")
    return Replicate() if tag == "replicate" else Partial()


def _decode_named(value, world):
    fields(value, "global_tensor_id", "d_tensor", "alias")
    tag, node = _branch(value["d_tensor"], "naive", "reshaped")
    naive = (
        fields(node, "underlying_d_tensor", "shape")["underlying_d_tensor"]
        if tag == "reshaped"
        else node
    )
    fields(naive, "global_tensor_meta", "placements", "mesh")
    meta = fields(naive["global_tensor_meta"], "global_shape", "dtype", "itemsize")
    meta = GlobalTensorMeta(
        shape(meta["global_shape"]), _text(meta["dtype"]), integer(meta["itemsize"], 1)
    )
    mesh, _ = _decode_mesh(naive["mesh"], single=True, world=world)
    placements = [_decode_placement(p) for p in array(naive["placements"])]
    tensor = NaiveDTensor(meta, placements, mesh)
    if tag == "reshaped":
        dims = shape(node["shape"])
        if prod(dims) != prod(meta.global_shape):
            raise ValueError("reshape changes tensor size")
        tensor = ReshapedDTensor(tensor, dims)
    return NamedDTensor(
        _text(value["global_tensor_id"]),
        tensor,
        [_text(a) for a in array(value["alias"])],
    )


def tensor_world(named):
    tensor = named.d_tensor
    mesh = (
        tensor.underlying_d_tensor if isinstance(tensor, ReshapedDTensor) else tensor
    ).mesh
    while not isinstance(mesh, SlotOuterProductMesh):
        mesh = mesh.underlying_mesh
    content = mesh.content_slots
    return (content.max if isinstance(content, LiteralMesh) else content.size).value


def _checked(value):
    result = value.check_constraints()
    if isinstance(result, Err):
        raise ValueError(result.value.msg)
    return value


def _slot_coordinates(mesh):
    """Resolve file geometry. Broadcast row and rank separately so rectangular
    slices only materialize the selected cells of the outer product.
    """
    if isinstance(mesh, SlotOuterProductMesh):
        content = mesh.content_slots
        if isinstance(content, LiteralMesh):
            columns = np.full(content.max.value, -1, dtype=np.int64)
            columns[content.ranks] = content.ranks
        else:
            columns = np.arange(content.size.value)
        rows = np.arange(mesh.tensor_slots.size.value)
        return np.broadcast_arrays(rows[:, None], columns)
    rows, columns = _slot_coordinates(mesh.underlying_mesh)
    if isinstance(mesh, ReshapedMesh):
        return rows.reshape(mesh.shape), columns.reshape(mesh.shape)
    slices = tuple(
        slice(None) if s is None else slice(s.start, s.stop, s.step)
        for s in mesh.slices
    )
    return rows[slices], columns[slices]


def _file_cells(meshes, row_count):
    cells = set()
    for mesh in meshes:
        rows, ranks = _slot_coordinates(mesh)
        selected = ranks >= 0
        rectangle = set(zip(rows[selected].tolist(), ranks[selected].tolist()))
        if cells & rectangle:
            raise ValueError("overlapping storage meshes in file")
        cells.update(rectangle)
    if not cells or max(cells)[0] >= row_count:
        raise ValueError("storage mesh does not cover valid tensor rows")
    return cells


def _check_payload_slots(named, entries):
    tensor = naive_of(named)
    # Partial describes a reduction contribution with no persistable payload.
    if any(isinstance(p, Partial) for p in tensor.placements):
        return
    _, ranks = _slot_coordinates(tensor.mesh)
    for coords, rank in np.ndenumerate(ranks):
        if rank < 0 or TensorComponentPos(named.global_tensor_id, int(rank)) in entries:
            continue
        if all(axis_runs_of(tensor, ranks.shape, coords)):
            raise ValueError(
                f"{named.global_tensor_id}: missing file slot for rank {rank}"
            )


def _file_positions(file, order, world_size):
    path = file["path"]
    positions = []
    for entry in array(file["entries"]):
        fields(entry, "tensor_id", "rank")
        pos = TensorComponentPos(_text(entry["tensor_id"]), integer(entry["rank"], 0))
        if pos.tensor_id not in order:
            raise ValueError(
                f"{path}: file slot references missing tensor {pos.tensor_id}"
            )
        if world_size is None or pos.rank >= world_size:
            raise ValueError(f"{path}: rank outside storage world")
        positions.append(pos)
    if not positions:
        raise ValueError(f"{path}: file has no slots")
    if len(set(positions)) != len(positions):
        raise ValueError(f"{path}: duplicate file slot")
    return positions


def rebuild_component(spec, world_size=None):
    fields(spec, "d_tensor_table", "physical_layout")
    named = fields(spec["d_tensor_table"], "named_d_tensors")["named_d_tensors"]
    rows = []
    for value in array(named):
        row = _decode_named(value, world_size)
        if world_size is None:
            world_size = tensor_world(row)
        rows.append(row)
    table = _checked(DTensorTable(rows))
    ids = [row.global_tensor_id for row in rows]
    order = {name: i for i, name in enumerate(ids)}
    physical = fields(spec["physical_layout"], "container_format", "files")
    entries, paths, filenames, occupied = {}, {}, set(), set()
    if physical["container_format"] not in ("safetensors", "distcp"):
        raise ValueError("invalid checkpoint container_format")

    def position(pos):
        return order[pos.tensor_id], pos.rank

    for file in array(physical["files"]):
        fields(file, "path", "meshes", "entries")
        path = file["path"]
        safe_relative(path)
        if path in filenames:
            raise ValueError(f"duplicate storage filename {path}")
        filenames.add(path)
        positions = _file_positions(file, order, world_size)
        meshes = [
            _decode_mesh(m, single=False, world=world_size)[0]
            for m in array(file["meshes"])
        ]
        cells = _file_cells(meshes, len(ids))
        if cells & occupied:
            raise ValueError("storage meshes overlap across files")
        occupied.update(cells)
        if any(position(pos) not in cells for pos in positions):
            raise ValueError(f"{path}: file slot outside storage mesh")
        leader = min(positions, key=position)
        if position(leader) != min(cells):
            raise ValueError(f"{path}: missing geometric leader")
        group = DisjointStorageMeshList(meshes, ids)
        entries.update(dict.fromkeys(positions, group))
        paths[leader] = path
    for named in rows:
        _check_payload_slots(named, entries)
    entries = dict(sorted(entries.items(), key=lambda item: position(item[0])))
    paths = dict(sorted(paths.items(), key=lambda item: position(item[0])))
    return table, PhysicalLayoutTable(physical["container_format"], entries, paths)
