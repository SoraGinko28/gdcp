"""One safetensors file per rank, with replicated tensors stored once."""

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
from gdtensor_conn.models import build_layout


def storage_mesh(world_size, ranks):
    """Canonical one-dimensional storage mesh for all ranks or one writer."""
    base = ReshapedMesh(
        SlotOuterProductMesh(
            ArrangedMesh(ConstantOne(1)), ArrangedMesh(WorldSize(world_size))
        ),
        [world_size],
    )
    if list(ranks) == list(range(world_size)):
        return base
    if len(ranks) != 1:
        raise ValueError("storage mesh must contain the world or one writer")
    return SlicedMesh(base, [Slice(ranks[0], ranks[0] + 1)])


def storage_placement(placements):
    """Store one logical copy, aligned with a single ordinary shard axis."""
    shards = [p for p in placements if type(p) is not Replicate]
    if not shards:
        return Replicate()
    if any(type(p) not in (Shard, StridedShard) for p in shards):
        raise ValueError("unsupported compute placement")
    if all(type(p) is Shard and p.axis == shards[0].axis for p in shards):
        return Shard(shards[0].axis)
    return Shard(0)


def _stored_tensor(named, order, world_size, row_major):
    tensor = named.d_tensor
    if type(tensor) is not NaiveDTensor or len(tensor.placements) not in (1, 2, 3):
        raise ValueError(
            f"{named.global_tensor_id}: expected a compute layout with one to three mesh axes"
        )
    placement = storage_placement(tensor.placements)
    if row_major and type(placement) is Shard:
        placement = Shard(0)
    ranks = [order % world_size] if type(placement) is Replicate else range(world_size)
    stored = NaiveDTensor(
        tensor.global_tensor_meta, [placement], storage_mesh(world_size, ranks)
    )
    return NamedDTensor(named.global_tensor_id, stored, named.alias)


def _storage_table(component, world_size, *, row_major=False):
    if world_size < 1:
        raise ValueError("world_size must be positive")
    return DTensorTable(
        [
            _stored_tensor(named, order, world_size, row_major)
            for order, named in enumerate(component.table.named_d_tensors)
        ]
    )


class PerRankPolicy:
    def plan(self, component, world_size):
        table = _storage_table(component, world_size)
        layout = build_layout(
            table,
            world_size,
            "safetensors",
            lambda order, rank, named: f"__{rank}_0.safetensors",
        )
        return table, layout
