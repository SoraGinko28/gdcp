"""Mixed ordinary shards must stay packed on both sides of a rank transfer."""

from math import prod
from types import SimpleNamespace

import pytest

import gdtensor.builder as gb
from gdcp import desc, policy
from gdtensor.io import rank_load, rank_save
from gdtensor.tag import WorldSize
from gdtensor_conn._geometry import _mesh
from gdtensor_conn.iobackend import _coalesced
from tests.support.setup_plans import Trace, compute_view, storage_view


class _DiskTrace(Trace):
    def _tile(self, path, base, width, counts, strides, buffer):
        span = width + sum((n - 1) * stride for n, stride in zip(counts, strides))
        assert span == len(buffer)
        assert _coalesced(width, counts, strides) == (span, (), ())
        self.ranges.append(span)
        return gb.Ok(None)

    _read_strided_to_buffer = _write_strided_from_buffer = _tile


def _component(shape, grid, placements):
    world = prod(grid)
    # Rank numbering need not follow the order of the storage files.
    mesh = gb.ReshapedMesh(
        gb.LiteralMesh(list(reversed(range(world))), WorldSize(world)), grid
    )
    tensor = gb.NaiveDTensor(gb.GlobalTensorMeta(shape, "F32", 4), placements, mesh)
    return SimpleNamespace(table=gb.DTensorTable([gb.NamedDTensor("weight", tensor)]))


@pytest.mark.parametrize(
    "shape,grid,axes",
    [
        ([13, 23], [4, 2], [1, 0]),
        ([7, 5, 13], [2, 2, 2], [2, 0, 1]),
        ([7, 5, 13], [2, 2, 2], [0, 2, 0]),
        ([7, 5, 13, 4], [2, 2, 2, 2], [3, 1, 0, 2]),
    ],
)
def test_one_packed_disk_run_per_mixed_shard(shape, grid, axes):
    world = prod(grid)
    placements = [gb.Shard(axis) for axis in axes]
    component = _component(shape, grid, placements)
    table, layout = policy.PerRankPolicy().plan(component, world)
    stored = table.named_d_tensors[0].d_tensor
    assert stored.placements == placements
    assert _mesh(stored.mesh).shape == tuple(grid)
    assert desc.rebuild_component(desc.describe_component(table, layout), world) == (
        table,
        layout,
    )
    compute = compute_view(component.table, Trace())
    for transfer in (rank_save, rank_load):
        total = 0
        for rank in range(world):
            trace = _DiskTrace()
            disk = storage_view(table, layout, trace)
            assert transfer(rank, compute, disk) == gb.Ok(None)
            (size,) = trace.ranges
            total += size
        assert total == prod(shape) * 4
    hf = policy._storage_table(component, world, row_major=True)
    assert hf.named_d_tensors[0].d_tensor.placements == [gb.Shard(0)]


def test_mixed_submesh_uses_innermost_shard_without_storing_replicas():
    component = _component(
        [7, 5, 13], [2, 2, 2], [gb.Replicate(), gb.Shard(2), gb.Shard(1)]
    )
    table, _ = policy.PerRankPolicy().plan(component, 8)
    stored = table.named_d_tensors[0].d_tensor
    assert stored.placements == [gb.Shard(2)]
    assert _mesh(stored.mesh).shape == (8,)


def test_writer_cost_follows_the_planned_grid_or_hf_rows():
    from gdcp._megatron_writers import _groups, _TRANSFER_COST

    component = _component([16, 24], [4, 2], [gb.Shard(1), gb.Shard(0)])
    compute = component.table.named_d_tensors[0].d_tensor
    for row_major, tiles in [(False, 1), (True, 4)]:
        table = policy._storage_table(component, 8, row_major=row_major)
        storage = table.named_d_tensors[0].d_tensor
        costs = [cost for _, _, _, cost in _groups(compute, storage)]
        assert costs == [8 * 6 * 4 + tiles * _TRANSFER_COST] * 8


def test_index_reuses_only_equal_rectangular_geometry():
    import sys
    from gdtensor.io import prepare_rank_load

    rows = []
    for i, axis in enumerate([0, 0, 1]):
        component = _component([16, 32], [4], [gb.Shard(axis)])
        rows.append(
            gb.NamedDTensor(str(i), component.table.named_d_tensors[0].d_tensor)
        )
    compute = gb.DTensorTable(rows)
    table, layout = policy.PerRankPolicy().plan(SimpleNamespace(table=compute), 4)
    calls = []

    def count(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "_ownership_at":
            calls.append(1)

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        result = prepare_rank_load(
            0, compute_view(compute, Trace()), storage_view(table, layout, Trace())
        )
    finally:
        sys.setprofile(previous)
    assert type(result) is gb.Ok
    assert len(calls) == 8
