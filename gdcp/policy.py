"""One safetensors file per rank, with replicated tensors stored once."""

from math import prod

from gdtensor.builder import (
    ArrangedMesh,
    DTensorTable,
    NaiveDTensor,
    NamedDTensor,
    Replicate,
    ReshapedMesh,
    Shard,
    StridedShard,
    Slice,
    SlicedMesh,
    SlotOuterProductMesh,
)
from gdtensor.tag import ConstantOne, WorldSize
from gdtensor_conn._geometry import _mesh
from gdtensor_conn.models import build_per_rank_layout


def storage_mesh(world_size, ranks, *, shape=None):
    """Canonical storage slots for the world or a single writer."""
    base = ReshapedMesh(
        SlotOuterProductMesh(
            ArrangedMesh(ConstantOne(1)), ArrangedMesh(WorldSize(world_size))
        ),
        [world_size] if shape is None else list(shape),
    )
    if list(ranks) == list(range(world_size)):
        return base
    if len(ranks) != 1 or shape is not None:
        raise ValueError("storage mesh must contain the world or one writer")
    return SlicedMesh(base, [Slice(ranks[0], ranks[0] + 1)])


def storage_placement(placements):
    """For a flat mesh, align packed rows with the innermost ordinary shard."""
    shards = [p for p in placements if type(p) is not Replicate]
    if not shards:
        return Replicate()
    if any(type(p) not in (Shard, StridedShard) for p in shards):
        raise ValueError("unsupported compute placement")
    if any(type(p) is StridedShard for p in shards):
        return Shard(0)
    return Shard(max(p.axis for p in shards))


def _storage_geometry(tensor, world_size, *, row_major=False):
    """Match mixed rectangular shards when they tile the storage world once.

    Preserve split order (including repeated axes) but use canonical file ranks.
    Replicas and submeshes must not create duplicate or missing storage slots.
    """
    flat = storage_placement(tensor.placements)
    if type(flat) is Replicate:
        return [flat], None
    if row_major:
        return [Shard(0)], None
    shards = [p for p in tensor.placements if type(p) is not Replicate]
    if all(type(p) is Shard for p in shards) and len({p.axis for p in shards}) > 1:
        shape = [
            n
            for n, p in zip(_mesh(tensor.mesh).shape, tensor.placements, strict=True)
            if type(p) is Shard
        ]
        if prod(shape) == world_size:
            return shards, shape
    return [flat], None


def _stored_tensor(named, order, world_size, row_major, geometries, meshes):
    tensor = named.d_tensor
    if type(tensor) is not NaiveDTensor or not tensor.placements:
        raise ValueError(
            f"{named.global_tensor_id}: expected a nonempty compute layout"
        )
    key = id(tensor.mesh), tuple(tensor.placements)
    if key not in geometries:
        geometries[key] = _storage_geometry(tensor, world_size, row_major=row_major)
    placements, shape = geometries[key]
    writer = order % world_size if type(placements[0]) is Replicate else None
    mesh_key = writer, tuple(shape or ())
    if mesh_key not in meshes:
        ranks = [writer] if writer is not None else range(world_size)
        meshes[mesh_key] = storage_mesh(world_size, ranks, shape=shape)
    mesh = meshes[mesh_key]
    stored = NaiveDTensor(tensor.global_tensor_meta, placements, mesh)
    return NamedDTensor(named.global_tensor_id, stored, named.alias)


def _storage_table(component, world_size, *, row_major=False):
    if world_size < 1:
        raise ValueError("world_size must be positive")
    geometries, meshes = {}, {}
    return DTensorTable(
        [
            _stored_tensor(named, order, world_size, row_major, geometries, meshes)
            for order, named in enumerate(component.table.named_d_tensors)
        ]
    )


class PerRankPolicy:
    def plan(self, component, world_size):
        table = _storage_table(component, world_size)
        layout = build_per_rank_layout(
            table,
            world_size,
            "safetensors",
            lambda rank: f"__{rank}_0.safetensors",
        )
        return table, layout
