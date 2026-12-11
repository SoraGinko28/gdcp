"""Compare public rank I/O with independent flat ownership and packed offsets."""

from math import prod

import numpy as np
import pytest

import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from gdtensor_conn import _geometry
from gdtensor_conn.models import build_layout
from tests.support.setup_plans import Trace, compute_view, storage_view


def _views(shape, grid, source, storage, trace):
    world = prod(grid)
    ranks = gb.ArrangedMesh(gt.WorldSize(world))
    slots = gb.SlotOuterProductMesh(gb.ArrangedMesh(gt.ConstantOne(1)), ranks)
    meta = gb.GlobalTensorMeta(list(shape), "I16", 2)
    c = gb.NaiveDTensor(meta, source, gb.ReshapedMesh(ranks, list(grid)))
    s = gb.NaiveDTensor(meta, storage, gb.ReshapedMesh(slots, list(grid)))
    ct = gb.DTensorTable([gb.NamedDTensor("x", c)])
    st = gb.DTensorTable([gb.NamedDTensor("x", s)])
    layout = build_layout(st, world, "safetensors", lambda t, rank, nd: str(rank))
    return compute_view(ct, trace), storage_view(st, layout, trace)


def _owned(view, side, rank):
    nd = view.d_tensor_table.named_d_tensors[0]
    return [
        byte
        for a, b in _geometry.owned_intervals(nd, side, rank)
        for byte in range(int(a) * 2, int(b) * 2)
    ]


def _expected_bytes(compute, storage, rank, world):
    local = set(_owned(compute, "compute", rank))
    mapped = {}
    for column in range(world):
        column_bytes = enumerate(_owned(storage, "storage", column))
        for offset, byte in ((i, b) for i, b in column_bytes if b in local):
            mapped.setdefault(byte, (str(column), offset))
    return mapped


def _actual_bytes(trace, saving):
    mapped = {}
    for first, second in zip(trace.ranges[::2], trace.ranges[1::2], strict=True):
        compute, storage = (first, second) if saving else (second, first)
        assert compute[:2] == ["compute", "x"]
        assert storage[0] == "storage"
        _, _, start, size = compute
        _, path, offset, stored = storage
        assert size == stored
        assert set(range(start, start + size)).isdisjoint(mapped)
        mapped.update({start + i: (path, offset + i) for i in range(size)})
    return mapped


@pytest.mark.parametrize(
    "shape,grid,source,storage,writers",
    [
        ((11,), (3,), [gb.Shard(0)], [gb.Shard(0)], {0, 1, 2}),
        ((7, 9), (3,), [gb.Shard(1)], [gb.Shard(0)], {0, 1, 2}),
        ((5, 7, 3), (3,), [gb.Shard(2)], [gb.Shard(1)], {0, 1, 2}),
        (
            (4, 5, 7, 3),
            (2, 2),
            [gb.Replicate(), gb.Shard(2)],
            [gb.Shard(0), gb.Shard(1)],
            {0, 1},
        ),
        (
            (5, 10, 3, 2),
            (2, 2),
            [gb.Shard(2), gb.Shard(1)],
            [gb.Shard(0), gb.Shard(3)],
            {0, 1, 2, 3},
        ),
        ((7, 0, 3), (3,), [gb.Shard(2)], [gb.Shard(0)], {0, 1, 2}),
        ((), (2,), [gb.Replicate()], [gb.Shard(0)], set()),
    ],
)
def test_rank_tile_copies_match_flat_byte_ownership(
    shape, grid, source, storage, writers
):
    if not shape:
        storage = [gb.Replicate()]
    trace = Trace()
    cv, sv = _views(shape, grid, source, storage, trace)
    for rank in range(prod(grid)):
        expected = _expected_bytes(cv, sv, rank, prod(grid))
        assert gio.rank_load(rank, cv, sv) == gb.Ok(None)
        assert _actual_bytes(trace, saving=False) == expected
        trace.ranges.clear()
        _check_save(
            rank, cv, sv, trace, expected if rank in writers else {}, bool(shape)
        )


def _check_save(rank, cv, sv, trace, expected, rectangular):
    result = gio.rank_save(rank, cv, sv)
    if not rectangular and rank == 0:
        assert isinstance(result, gb.Err) and isinstance(
            result.value, gb.CheckFailedError
        )
    else:
        assert result == gb.Ok(None)
        assert _actual_bytes(trace, saving=True) == expected
    trace.ranges.clear()


def test_partial_and_missing_slot_fail_before_access():
    trace = Trace()
    cv, sv = _views((5, 7, 3), (2,), [gb.Shard(2)], [gb.Shard(0)], trace)
    pos = gb.TensorComponentPos("x", 0)
    del sv.physical_layout.file_paths[pos]
    del sv.physical_layout.tensor_entries[pos]
    assert gio.rank_load(0, cv, sv) == gb.Err(
        gb.InvalidArgumentError("src_view", "no source covers 42 destination elements")
    )
    assert gio.rank_save(0, cv, sv) == gb.Err(
        gb.InvalidArgumentError(
            "physical_layout", "x: 42 compute elements have no physical storage"
        )
    )
    cv.d_tensor_table.named_d_tensors[0].d_tensor.placements[:] = [gb.Partial()]
    for operation in (gio.rank_save, gio.rank_load):
        result = operation(0, cv, sv)
        assert isinstance(result, gb.Err) and isinstance(
            result.value, gb.InvalidArgumentError
        )
        assert "Partial" in result.value.msg
    assert not trace.ranges


class _TileProbe(Trace):
    def __init__(self):
        super().__init__()
        self.tiles = []

    def _tile(self, key, base, width, counts, strides, buffer):
        assert width * prod(counts) == len(buffer) <= 4 << 20
        self.tiles.append((key, base, width, counts, strides))
        return gb.Ok(None)

    _read_strided_to_buffer = _write_strided_from_buffer = _tile


@pytest.mark.parametrize(
    "shape,storage_axis,parts",
    [
        ((5_000_001, 2), 1, 3),  # Millions of disjoint rows in one tile.
        ((9, 2, 1 << 20), 0, 5),  # Tiles split by outer repetitions.
        ((2, 2, (4 << 20) + 2), 0, 6),  # One row exceeds the buffer.
    ],
)
def test_rectangular_rank_io_avoids_row_expansion_and_bounds_staging(
    monkeypatch, shape, storage_axis, parts
):
    def expand(*args, **kwargs):
        pytest.fail("rectangular ownership expanded to individual rows")

    monkeypatch.setattr(np, "meshgrid", expand)
    monkeypatch.setattr(_geometry, "_box_intervals", expand)
    trace = _TileProbe()
    cv, sv = _views(shape, (2,), [gb.Shard(1)], [gb.Shard(storage_axis)], trace)
    for operation in (gio.rank_save, gio.rank_load):
        assert operation(0, cv, sv) == gb.Ok(None)
        assert not trace.ranges
        assert len(trace.tiles) == parts * 2
        assert (
            sum(width * prod(counts) for _, _, width, counts, _ in trace.tiles)
            == prod(shape) * 2
        )
        trace.tiles.clear()


def test_mixed_tensor_plans_keep_column_shards_compact():
    grid = (2,)
    trace = _TileProbe()
    cv, sv = _views((260, 8), grid, [gb.Shard(1)], [gb.Shard(0)], trace)
    for name, placement in (
        ("fc1", gb.StridedShard(0, 2)),
        ("many", gb.StridedShard(0, 65)),
        ("reshape", gb.Shard(0)),
        ("replica", gb.Replicate()),
    ):
        for view, disk in [(cv, False), (sv, True)]:
            template = view.d_tensor_table.named_d_tensors[0].d_tensor
            tensor = gb.NaiveDTensor(
                template.global_tensor_meta,
                [gb.Shard(0) if disk else placement],
                template.mesh,
            )
            view.d_tensor_table.named_d_tensors.append(gb.NamedDTensor(name, tensor))
            view.tensor_ids.append(name)
    # Same logical tensor with different physical axes in the two views.
    row = next(
        nd
        for nd in cv.d_tensor_table.named_d_tensors
        if nd.global_tensor_id == "reshape"
    )
    row.d_tensor.global_tensor_meta = gb.GlobalTensorMeta([130, 16], "I16", 2)
    row.d_tensor = gb.ReshapedDTensor(row.d_tensor, [260, 8])
    sv.physical_layout = build_layout(
        sv.d_tensor_table, 2, "safetensors", lambda order, rank, nd: str(rank)
    )
    for rank in range(2):
        for saving in (True, False):
            assert (gio.rank_save if saving else gio.rank_load)(rank, cv, sv) == gb.Ok(
                None
            )
            ranged = {r[1] for r in trace.ranges if r[0] == "compute"}
            assert "reshape" in ranged and ranged <= {"reshape", "many"}
            assert any(key == "fc1" for key, *_ in trace.tiles)
            assert sum(key == "x" for key, *_ in trace.tiles) == 2
            trace.tiles.clear()
            trace.ranges.clear()


@pytest.mark.parametrize("op", ["save", "load", "prepared_load"])
def test_session_callback_cannot_change_validated_copy_order(op):
    source = np.arange(1, 17, dtype=np.uint8)
    target = np.zeros_like(source)
    written = []

    class Bytes(Trace):
        def read_to_buffer(self, global_range, read_to_buffer):
            return read_to_buffer(source.ctypes.data, global_range.size)

        def write_from_buffer(self, global_range, write_from_buffer):
            written.append(global_range.size)
            return write_from_buffer(target.ctypes.data, global_range.size)

    cv, sv = _views((8,), (1,), [gb.Shard(0)], [gb.Shard(0)], Bytes())
    saving = op == "save"
    begin = sv.begin_save if saving else sv.begin_load
    assert begin is not None

    def clear_ids(view, rank):
        cv.tensor_ids.clear()
        return begin(view, rank)

    if saving:
        sv.begin_save = clear_ids
        result = gio.rank_save(0, cv, sv)
    else:
        sv.begin_load = clear_ids
        prepared = None
        if op == "prepared_load":
            _, prepared = gio.prepare_rank_load(0, cv, sv).value
            assert prepared is not None
        result = gio.rank_load(0, cv, sv, prepared=prepared)
    assert result == gb.Ok(None)
    assert sum(written) == 16
    assert target.tobytes() == source.tobytes()


@pytest.mark.parametrize("logical", [(2048, 16), (512, 64)])
def test_identity_reshape_strided_tiles_match_flat_bytes(logical):
    trace = _TileProbe()
    shape = (2048, 16)
    cv, sv = _views(shape, (2,), [gb.StridedShard(1, 2)], [gb.Shard(0)], trace)
    for view in (cv, sv):
        row = view.d_tensor_table.named_d_tensors[0]
        row.d_tensor = gb.ReshapedDTensor(row.d_tensor, list(logical))
    for rank in range(2):
        expected = _expected_bytes(cv, sv, rank, 2)
        for operation in (gio.rank_save, gio.rank_load):
            assert operation(rank, cv, sv) == gb.Ok(None)
            _check_tile_byte_mapping(trace, expected, operation is gio.rank_save)
            trace.tiles.clear()


def _tile_addresses(tile):
    key, base, width, counts, strides = tile
    offsets = (
        base + sum(i * s for i, s in zip(index, strides))
        for index in np.ndindex(*counts)
    )
    return (address for start in offsets for address in range(start, start + width))


def _check_tile_byte_mapping(trace, expected, saving):
    assert not trace.ranges
    assert len(trace.tiles) == 8  # Four transfers, one callback per endpoint.
    mapped = {}
    for a, b in zip(trace.tiles[::2], trace.tiles[1::2], strict=True):
        compute, storage = (a, b) if saving else (b, a)
        offsets = zip(_tile_addresses(compute), _tile_addresses(storage), strict=True)
        mapped.update((src, (storage[0], dst)) for src, dst in offsets)
    assert mapped == expected
