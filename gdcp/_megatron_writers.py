"""Select one Megatron save participant per distinct shard of a replicated mesh."""

from dataclasses import replace
from math import prod

import numpy as np

from gdtensor.builder import DTensorTable, LiteralMesh, Replicate, ReshapedMesh
from gdtensor.tag import WorldSize
from gdtensor_conn._geometry import _mesh, naive_of
from gdtensor_conn._runs import axis_runs_of

from .policy import storage_placement

# Charge one page of work per expected storage tile. This keeps
# many short transfers from looking free alongside large sequential writes.
_TRANSFER_COST = 4096


def _cost(tensor, shape, coordinate, world_size):
    axes = axis_runs_of(tensor, shape, coordinate)
    elements = prod(sum(b - a for a, b in runs) for runs in axes)
    if not elements:
        return 0
    meta = tensor.global_tensor_meta
    disk = storage_placement(tensor.placements)
    tiles = 1
    if type(disk) is not Replicate:
        axis = disk.axis
        chunk = max(1, -(-meta.global_shape[axis] // world_size))
        tiles = sum((b - 1) // chunk - a // chunk + 1 for a, b in axes[axis])
        tiles *= prod(len(runs) for i, runs in enumerate(axes) if i != axis)
    return elements * meta.itemsize + tiles * _TRANSFER_COST


def _groups(tensor, world_size):
    cells = _mesh(tensor.mesh)
    shape = tuple(
        1 if type(p) is Replicate else n
        for p, n in zip(tensor.placements, cells.shape, strict=True)
    )
    for coord in np.ndindex(shape):
        index = tuple(
            slice(None) if type(p) is Replicate else i
            for p, i in zip(tensor.placements, coord)
        )
        ranks = tuple(int(r) for r in np.asarray(cells[index]).flat)
        yield shape, coord, ranks, _cost(tensor, cells.shape, coord, world_size)


def _writer_choices(rows, world_size, loads):
    choices, meshes = [], {}
    for row, named in enumerate(rows):
        tensor = naive_of(named)
        groups = _groups(tensor, world_size)
        _collect_choices(groups, row, loads, choices, meshes)
    return choices, meshes


def _collect_choices(groups, row, loads, choices, meshes):
    for shape, coord, ranks, cost in groups:
        if len(ranks) == 1:
            loads[ranks[0]] += cost
            continue
        if row not in meshes:
            meshes[row] = np.empty(shape, dtype=int)
        choices.append((-cost, row, coord, ranks))


def balanced_save_view(compute, world_size):
    """Project only the execution view; each replica axis becomes size one.

    Sharded coordinates stay in place. Rank-local data, replica verification,
    stream ordering, and the on-disk table all use the original metadata.
    """
    if world_size == 1:
        return compute
    rows = compute.d_tensor_table.named_d_tensors
    loads = [0] * world_size
    choices, meshes = _writer_choices(rows, world_size, loads)
    if not choices:
        return compute
    for negative_cost, row, coord, ranks in sorted(choices):
        writer = min(ranks, key=lambda rank: (loads[rank], rank))
        meshes[row][coord] = writer
        loads[writer] -= negative_cost
    projected = list(rows)
    for row, cells in meshes.items():
        named = rows[row]
        tensor = naive_of(named)
        mesh = ReshapedMesh(
            LiteralMesh(cells.ravel().tolist(), WorldSize(world_size)),
            list(cells.shape),
        )
        shard = replace(tensor, mesh=mesh)
        dt = (
            shard
            if named.d_tensor is tensor
            else replace(named.d_tensor, underlying_d_tensor=shard)
        )
        projected[row] = replace(named, d_tensor=dt)
    return replace(compute, d_tensor_table=DTensorTable(projected))
