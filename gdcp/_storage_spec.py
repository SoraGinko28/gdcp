"""Lossless JSON representation of the tensor table and physical layout."""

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
from gdtensor.layout import per_rank_layout, rank_layout_world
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
                "slices": [
                    {"start": s.start, "stop": s.stop, "step": s.step}
                    if s is not None
                    else None
                    for s in mesh.slices
                ],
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


class _RowEncoder:
    """Encode repeated geometry once, as JSON values or serialized fragments."""

    def __init__(self, encode=lambda value: value):
        self.encode = encode
        self.meshes = {}
        self.placements = {}

    def geometry(self, tensor):
        mesh = tensor.mesh
        placements = tuple(tensor.placements)
        encoded_mesh = self.meshes.get(mesh)
        if encoded_mesh is None:
            encoded_mesh = self.meshes[mesh] = self.encode(_encode_mesh(mesh))
        encoded_placements = self.placements.get(placements)
        if encoded_placements is None:
            encoded_placements = self.placements[placements] = self.encode(
                [_encode_placement(p) for p in placements]
            )
        return encoded_placements, encoded_mesh


def _encode_meta(meta):
    return {
        "global_shape": list(meta.global_shape),
        "dtype": meta.dtype,
        "itemsize": meta.itemsize,
    }


def _encode_named(named, encoder=None):
    tensor = naive_of(named)
    placements, mesh = (encoder or _RowEncoder()).geometry(tensor)
    naive = {
        "global_tensor_meta": _encode_meta(tensor.global_tensor_meta),
        "placements": placements,
        "mesh": mesh,
    }
    if isinstance(named.d_tensor, ReshapedDTensor):
        value = {
            "reshaped": {"underlying_d_tensor": naive, "shape": named.d_tensor.shape}
        }
    else:
        value = {"naive": naive}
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


def _ordered_files(rows, layout):
    """Group references to existing keys, never per-slot dictionaries.

    Layout builders emit either file-major or row-major entries. Both are
    already ordered within each file. Only sort buckets that need it.
    """
    order = {row.global_tensor_id: i for i, row in enumerate(rows)}
    paths = layout_paths(layout)
    files = {}
    for pos, group in layout.tensor_entries.items():
        path = paths[id(group)]
        if path not in files:
            safe_relative(path)
            files[path] = []
        files[path].append(pos)

    def priority(pos):
        return order[pos.tensor_id], pos.rank

    result = []
    for path, positions in files.items():
        previous = (-1, -1)
        for pos in positions:
            current = priority(pos)
            if current < previous:
                positions.sort(key=priority)
                break
            previous = current
        first = layout.tensor_entries[positions[0]]
        result.append((path, first.disjoint_storage_mesh_list, positions))
    if any(
        priority(result[i][2][0]) < priority(result[i - 1][2][0])
        for i in range(1, len(result))
    ):
        result.sort(key=lambda file: priority(file[2][0]))
    return result


def describe_component(table, layout):
    rows = table.named_d_tensors
    encoder = _RowEncoder()
    files = [
        {
            "path": path,
            "meshes": [_encode_mesh(m) for m in meshes],
            "entries": [
                {"tensor_id": pos.tensor_id, "rank": pos.rank} for pos in positions
            ],
        }
        for path, meshes, positions in _ordered_files(rows, layout)
    ]
    return {
        "d_tensor_table": {
            "named_d_tensors": [_encode_named(row, encoder) for row in rows]
        },
        "physical_layout": {
            "container_format": layout.container_format,
            "files": files,
        },
    }


def stream_component(write, encode, table, layout):
    """Stream the v1 field order. All variable values use the compact JSON encoder."""
    rows = table.named_d_tensors
    encoder = _RowEncoder(encode)
    names, ranks = {}, {}
    write(b'{"d_tensor_table":{"named_d_tensors":[')
    for i, row in enumerate(rows):
        if i:
            write(b",")
        name = names[row.global_tensor_id] = encode(row.global_tensor_id)
        tensor = naive_of(row)
        placements, mesh = encoder.geometry(tensor)
        write(b'{"global_tensor_id":' + name + b',"d_tensor":{')
        reshaped = isinstance(row.d_tensor, ReshapedDTensor)
        write(b'"reshaped":{"underlying_d_tensor":' if reshaped else b'"naive":')
        write(
            b'{"global_tensor_meta":' + encode(_encode_meta(tensor.global_tensor_meta))
        )
        write(b',"placements":' + placements + b',"mesh":' + mesh + b"}")
        if reshaped:
            write(b',"shape":' + encode(row.d_tensor.shape) + b"}")
        write(b'},"alias":' + encode(row.alias) + b"}")
    write(
        b']},"physical_layout":{"container_format":'
        + encode(layout.container_format)
        + b',"files":['
    )
    for i, (path, meshes, positions) in enumerate(_ordered_files(rows, layout)):
        if i:
            write(b",")
        write(b'{"path":' + encode(path) + b',"meshes":[')
        for j, mesh in enumerate(meshes):
            if j:
                write(b",")
            write(encode(_encode_mesh(mesh)))
        write(b'],"entries":[')
        for j, pos in enumerate(positions):
            if pos.rank not in ranks:
                ranks[pos.rank] = encode(pos.rank)
            prefix = b',{"tensor_id":' if j else b'{"tensor_id":'
            write(prefix + names[pos.tensor_id] + b',"rank":' + ranks[pos.rank] + b"}")
        write(b"]}")
    write(b"]}}")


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
        return None, size
    ranks = [integer(rank, 0) for rank in array(node["ranks"])]
    if not ranks or max(ranks) >= size or len(set(ranks)) != len(ranks):
        raise ValueError("invalid literal storage ranks")
    return tuple(ranks), size


def _decode_mesh(value, *, single, world, cache=None):
    """Return the mesh and its dimensions, checking transforms before resolution."""
    # Only intern *validated* fields. Raw JSON equality aliases True, 1 and 1.0.
    if cache is None:
        cache = {}
    tag, node = _branch(value, "slot_outer_product", "reshaped", "sliced")
    if tag == "slot_outer_product":
        fields(node, "tensor_slots", "content_slots")
        size = fields(node["tensor_slots"], "size")["size"]
        key = "constant_one" if single else "tensor_count"
        rows = integer(fields(size, key)[key], 1)
        if single and rows != 1:
            raise ValueError("invalid tensor slot count")
        ranks, width = _decode_content(node["content_slots"], world)
        signature = tag, rows, width, ranks
        if signature not in cache:
            content = (
                ArrangedMesh(WorldSize(width))
                if ranks is None
                else LiteralMesh(ranks, WorldSize(width))
            )
            slots = ConstantOne(rows) if single else TensorCount(rows)
            cache[signature] = (
                SlotOuterProductMesh(ArrangedMesh(slots), content),
                (rows, width),
            )
        return cache[signature]
    fields(node, "underlying_mesh", "shape" if tag == "reshaped" else "slices")
    base, dims = _decode_mesh(
        node["underlying_mesh"], single=single, world=world, cache=cache
    )
    if tag == "reshaped":
        dims_out = shape(node["shape"])
        if prod(dims_out) != prod(dims):
            raise ValueError("reshape changes mesh size")
        signature = tag, id(base), tuple(dims_out)
        if signature not in cache:
            cache[signature] = ReshapedMesh(base, dims_out), dims_out
        return cache[signature]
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
        parts.append((start, stop, step))
        dims_out.append(length)
    signature = tag, id(base), tuple(parts)
    if signature not in cache:
        slices = [Slice(*part) if part is not None else None for part in parts]
        cache[signature] = SlicedMesh(base, slices), dims_out
    return cache[signature]


def _decode_placement(value, cache):
    tag, node = _branch(value, "shard", "replicate", "partial")
    if tag == "shard":
        axis = integer(fields(node, "axis")["axis"], 0)
        if axis not in cache:
            cache[axis] = Shard(axis)
        return cache[axis]
    if node is not None:
        raise ValueError(f"{tag} requires null")
    if tag not in cache:
        cache[tag] = Replicate() if tag == "replicate" else Partial()
    return cache[tag]


def _decode_named(value, world, meshes, placement_cache):
    fields(value, "global_tensor_id", "d_tensor", "alias")
    tag, node = _branch(value["d_tensor"], "naive", "reshaped")
    naive = (
        fields(node, "underlying_d_tensor", "shape")["underlying_d_tensor"]
        if tag == "reshaped"
        else node
    )
    tensor = _decode_naive(naive, world, meshes, placement_cache)
    meta = tensor.global_tensor_meta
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


def _slot_axes(mesh):
    """Compose consecutive slices as ranges in the nearest unsliced mesh."""
    if isinstance(mesh, SlotOuterProductMesh):
        content = mesh.content_slots
        width = (
            content.max if isinstance(content, LiteralMesh) else content.size
        ).value
        return mesh, (range(mesh.tensor_slots.size.value), range(width))
    if isinstance(mesh, ReshapedMesh):
        return mesh, tuple(map(range, mesh.shape))
    base, axes = _slot_axes(mesh.underlying_mesh)
    return base, tuple(
        axis if s is None else axis[slice(s.start, s.stop, s.step)]
        for axis, s in zip(axes, mesh.slices)
    )


def _axis_values(axis, indices):
    # A singleton slice can have an arbitrarily large Python integer step.
    if len(axis) == 1:
        return np.full_like(indices, axis.start)
    return axis.start + indices * axis.step


def _slot_coordinates(mesh):
    """Resolve only the final grid, retaining row coordinates even at holes."""
    base, axes = _slot_axes(mesh)
    shape = tuple(map(len, axes))
    if not prod(shape):
        return np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.int64)
    if isinstance(base, SlotOuterProductMesh):
        rows, columns = (
            np.fromiter(axis, dtype=np.int64, count=len(axis)) for axis in axes
        )
        rows = rows[:, None]
    else:
        # A reshape preserves C-order offsets. Undo each intervening slice
        # before interpreting those offsets in the next underlying shape.
        flat = np.arange(prod(shape), dtype=np.int64)
        while isinstance(base, ReshapedMesh):
            if any(axis != range(n) for axis, n in zip(axes, base.shape)):
                mapped = np.zeros_like(flat)
                stride = 1
                for size, axis in zip(reversed(base.shape), reversed(axes)):
                    flat, coord = np.divmod(flat, len(axis))
                    mapped += _axis_values(axis, coord) * stride
                    stride *= size
                flat = mapped
            base, axes = _slot_axes(base.underlying_mesh)
        row, col = np.divmod(flat, len(axes[1]))
        rows = _axis_values(axes[0], row).reshape(shape)
        columns = _axis_values(axes[1], col).reshape(shape)
    content = base.content_slots
    if isinstance(content, LiteralMesh):
        present = dict.fromkeys(columns.flat, -1)
        for rank in content.ranks:
            column = rank if rank >= 0 else rank + content.max.value
            if column in present:
                present[column] = rank
        columns = np.fromiter(
            (present[rank] for rank in columns.flat),
            dtype=np.int64,
            count=columns.size,
        ).reshape(columns.shape)
    return np.broadcast_arrays(rows, columns)


def _add_rows(cells, rank, rows, error):
    # A merged per-rank file needs only one range. Materialize a set only
    # when a second rectangle covers the same rank.
    covered = cells.get(rank)
    if covered is None:
        cells[rank] = rows
        return
    if isinstance(covered, range):
        covered = cells[rank] = set(covered)
    count = len(covered)
    covered.update(rows)
    if len(covered) != count + len(rows):
        raise ValueError(error)


def _file_cells(meshes, row_count):
    """Index covered rows by rank, including cells with no payload entry."""
    cells = {}
    overlap = "overlapping storage meshes in file"
    for mesh in meshes:
        base, axes = _slot_axes(mesh)
        if isinstance(base, SlotOuterProductMesh):
            rows, ranks = axes
            if not rows:
                continue
            content = base.content_slots
            if isinstance(content, LiteralMesh):
                ranks = [rank for rank in content.ranks if rank in ranks]
            for rank in ranks:
                _add_rows(cells, rank, rows, overlap)
        else:
            rows, ranks = _slot_coordinates(mesh)
            for row, rank in zip(rows.flat, ranks.flat):
                if rank >= 0:
                    _add_rows(cells, int(rank), {int(row)}, overlap)
    first = None
    for rank, rows in cells.items():
        if isinstance(rows, range):
            low, high = (rows[0], rows[-1]) if rows.step > 0 else (rows[-1], rows[0])
        else:
            low, high = min(rows), max(rows)
        if high >= row_count:
            raise ValueError("storage mesh does not cover valid tensor rows")
        if first is None or (low, rank) < first:
            first = low, rank
    if first is None:
        raise ValueError("storage mesh does not cover valid tensor rows")
    return cells, first


def _payload_geometry(mesh):
    base, axes = _slot_axes(mesh)
    shape = tuple(map(len, axes))
    # A single tensor has one row. Reshaping the full row preserves rank
    # order, and a one-dimensional slice selects ranks directly.
    if isinstance(base, SlotOuterProductMesh):
        ranks = axes[1]
        content = base.content_slots
    elif isinstance(base.underlying_mesh, SlotOuterProductMesh) and (
        len(axes) == 1 or all(axis == range(n) for axis, n in zip(axes, base.shape))
    ):
        ranks = axes[0] if len(axes) == 1 else range(prod(shape))
        content = base.underlying_mesh.content_slots
    else:
        ranks = _slot_coordinates(mesh)[1].ravel()
        ranks.setflags(write=False)
        content = None
    return shape, ranks, content


def _check_payload_slots(named, entries, geometries=None):
    """Check one tensor against its rank-indexed file entries."""
    tensor = naive_of(named)
    # Partial describes a reduction contribution with no persistable payload.
    if any(isinstance(p, Partial) for p in tensor.placements):
        return
    key = id(tensor.mesh)
    if geometries is None:
        geometries = {}
    if key not in geometries:
        geometries[key] = _payload_geometry(tensor.mesh)
    shape, ranks, content = geometries[key]
    # _file_positions enforces unique in-range ranks and files cannot overlap.
    if isinstance(content, ArrangedMesh) and len(entries) == content.size.value:
        return
    if isinstance(content, LiteralMesh):
        # Holes consume coordinates, but only selected literal ranks can own
        # data. Preserve traversal order for the first missing-slot diagnostic.
        missing = sorted(
            (ranks.index(rank), rank)
            for rank in content.ranks
            if rank in ranks and rank not in entries
        )
    else:
        missing = (
            (index, rank)
            for index, rank in enumerate(ranks)
            if rank >= 0 and rank not in entries
        )
    for index, rank in missing:
        coords = [0] * len(shape)
        for axis in reversed(range(len(shape))):
            index, coords[axis] = divmod(index, shape[axis])
        if all(axis_runs_of(tensor, shape, tuple(coords))):
            raise ValueError(
                f"{named.global_tensor_id}: missing file slot for rank {rank}"
            )


def _file_positions(file, order, world_size):
    path = file["path"]
    positions = []
    for entry in array(file["entries"]):
        fields(entry, "tensor_id", "rank")
        name, rank = _text(entry["tensor_id"]), integer(entry["rank"], 0)
        if name not in order:
            raise ValueError(f"{path}: file slot references missing tensor {name}")
        if world_size is None or rank >= world_size:
            raise ValueError(f"{path}: rank outside storage world")
        positions.append((order[name], rank))
    if not positions:
        raise ValueError(f"{path}: file has no slots")
    if len(set(positions)) != len(positions):
        raise ValueError(f"{path}: duplicate file slot")
    return positions


def _index_files(physical, ids, world_size):
    """Validate geometry before building the public layout in tensor order."""
    order = {name: i for i, name in enumerate(ids)}
    by_row = [{} for _ in ids]
    paths, filenames, occupied = {}, set(), {}
    if physical["container_format"] not in ("safetensors", "distcp"):
        raise ValueError("invalid checkpoint container_format")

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
        cells, first = _file_cells(meshes, len(ids))
        for rank, covered in cells.items():
            _add_rows(occupied, rank, covered, "storage meshes overlap across files")
        if any(row not in cells.get(rank, ()) for row, rank in positions):
            raise ValueError(f"{path}: file slot outside storage mesh")
        if first not in positions:
            raise ValueError(f"{path}: missing geometric leader")
        group = DisjointStorageMeshList(meshes, ids)
        for row, rank in positions:
            by_row[row][rank] = group
        paths[first] = path
    return by_row, paths


def rebuild_component(spec, world_size=None):
    if type(spec) is dict and "templates" in spec:
        return _rebuild_rank_component(spec, world_size)
    fields(spec, "d_tensor_table", "physical_layout")
    named = fields(spec["d_tensor_table"], "named_d_tensors")["named_d_tensors"]
    rows = []
    meshes, placements, geometries = {}, {}, {}
    for value in array(named):
        row = _decode_named(value, world_size, meshes, placements)
        if world_size is None:
            world_size = tensor_world(row)
        rows.append(row)
    table = _checked(DTensorTable(rows))
    ids = [row.global_tensor_id for row in rows]
    physical = fields(spec["physical_layout"], "container_format", "files")
    by_row, paths = _index_files(physical, ids, world_size)
    # The same per-row index supports payload checks and ordered output.
    # Construct each public key only after validating the manifest.
    entries = {}
    for named, slots in zip(rows, by_row):
        _check_payload_slots(named, slots, geometries)
        for rank in sorted(slots):
            entries[TensorComponentPos(named.global_tensor_id, rank)] = slots[rank]
    paths = {
        TensorComponentPos(ids[row], rank): paths[row, rank]
        for row, rank in sorted(paths)
    }
    return table, PhysicalLayoutTable(physical["container_format"], entries, paths)


def _decode_naive(naive, world, meshes, placement_cache):
    fields(naive, "global_tensor_meta", "placements", "mesh")
    meta = fields(naive["global_tensor_meta"], "global_shape", "dtype", "itemsize")
    meta = GlobalTensorMeta(
        shape(meta["global_shape"]), _text(meta["dtype"]), integer(meta["itemsize"], 1)
    )
    mesh, _ = _decode_mesh(naive["mesh"], single=True, world=world, cache=meshes)
    placements = [
        _decode_placement(p, placement_cache) for p in array(naive["placements"])
    ]
    return NaiveDTensor(meta, placements, mesh)


def rank_recipe(table, layout):
    """Only use v2 when every storage row and every file is representable."""
    if layout.container_format != "safetensors":
        return None
    for row in table.named_d_tensors:
        if type(row.d_tensor) is not NaiveDTensor or any(
            type(n) is not int for n in row.d_tensor.global_tensor_meta.global_shape
        ):
            return None
    return rank_layout_world(table, layout)


def stream_rank_component(write, encode, table, layout, world):
    """v2 stores actual storage meshes (including replica writers) once.

    Rows are [tensor_id, template_index, aliases]. Each file packs exactly
    the nonempty slots of its column, in row order, without gaps.
    """
    templates, indices = [], {}
    write(b'{"rows":[')
    for i, row in enumerate(table.named_d_tensors):
        tensor = row.d_tensor
        meta = tensor.global_tensor_meta
        key = (
            tuple(meta.global_shape),
            meta.dtype,
            meta.itemsize,
            tuple(tensor.placements),
            id(tensor.mesh),
        )
        if key not in indices:
            indices[key] = len(templates)
            templates.append(_encode_named(row)["d_tensor"]["naive"])
        if i:
            write(b",")
        write(encode([row.global_tensor_id, indices[key], row.alias]))
    files = []
    for leader, path in sorted(layout.file_paths.items(), key=lambda pair: pair[1]):
        safe_relative(path)
        files.append({"rank": leader.rank, "path": path})
    write(b'],"templates":' + encode(templates))
    write(
        b',"physical_layout":'
        + encode(
            {"container_format": "safetensors", "world_size": world, "files": files}
        )
        + b"}"
    )


def _rebuild_rank_component(spec, world_size):
    fields(spec, "rows", "templates", "physical_layout")
    physical = fields(
        spec["physical_layout"], "container_format", "world_size", "files"
    )
    world = integer(physical["world_size"], 1)
    if world_size is not None and world != world_size:
        raise ValueError("storage mesh world_size mismatch")
    if physical["container_format"] != "safetensors":
        raise ValueError("invalid per-rank container_format")
    paths = {}
    for file in array(physical["files"]):
        fields(file, "rank", "path")
        rank = integer(file["rank"], 0)
        safe_relative(file["path"])
        if rank >= world or rank in paths:
            raise ValueError("invalid or duplicate storage rank")
        paths[rank] = file["path"]
    if len(set(paths.values())) != len(paths):
        raise ValueError("duplicate storage filename")
    meshes, placements = {}, {}
    templates = [
        _checked(_decode_naive(value, world, meshes, placements))
        for value in array(spec["templates"])
    ]
    rows, used = [], set()
    for value in array(spec["rows"]):
        name, index, aliases = array(value)
        if integer(index, 0) >= len(templates):
            raise ValueError("invalid storage template index")
        used.add(index)
        template = templates[index]
        meta = template.global_tensor_meta
        tensor = NaiveDTensor(
            GlobalTensorMeta(meta.global_shape, meta.dtype, meta.itemsize),
            list(template.placements),
            template.mesh,
        )
        rows.append(
            NamedDTensor(_text(name), tensor, [_text(a) for a in array(aliases)])
        )
    if len(used) != len(templates):
        raise ValueError("unused storage template")
    table = _checked(DTensorTable(rows))
    try:
        layout = per_rank_layout(table, world, "safetensors", paths.__getitem__)
    except KeyError as exc:
        raise ValueError(f"missing storage file for rank {exc}") from exc
    if len(layout.file_paths) != len(paths):
        raise ValueError("unexpected storage file for empty column")
    return table, layout
