"""Interval plans copy column-sharded rows as bounded strided tiles.

A StridedShard compute placement makes the public executors plan one byte
range per row. These tests observe, only through the public IO entry points
and accessor callbacks, that the executor batches each arithmetic row run into
one strided tile per side, never across a storage slot, and moves the same
bytes as the per-range path.
"""

import numpy as np
import pytest

import gdtensor.access as ga
import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from tests.support.memory import Load, Memory, Save

ROWS, COLS = 6, 8  # I16, so one row is 16 bytes and a rank owns 8 of them.


class Counting(Memory):
    """Flat bytes with range callbacks and optional strided tile callbacks."""

    def __init__(self, data, strided):
        super().__init__(data)
        self.ranges, self.tiles = 0, []
        if not strided:
            self._read_strided_to_buffer = None
            self._write_strided_from_buffer = None

    def _call(self, rng, callback):
        self.ranges += 1
        return super()._call(rng, callback)

    def _rows(self, base, width, counts, strides):
        self.tiles.append((base, width, tuple(counts), tuple(strides)))
        offsets = [base]
        for count, stride in zip(counts, strides):
            offsets = [o + i * stride for o in offsets for i in range(count)]
        return offsets

    @ga._bind_strided_to(Memory.read_to_buffer)
    def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
        for row, start in enumerate(self._rows(base, width, counts, strides)):
            buffer[row * width : (row + 1) * width] = self.data[start : start + width]
        return gb.Ok(None)

    @ga._bind_strided_to(Memory.write_from_buffer)
    def _write_strided_from_buffer(self, key, base, width, counts, strides, buffer):
        packed = np.frombuffer(buffer, dtype=np.uint8)
        for row, start in enumerate(self._rows(base, width, counts, strides)):
            self.data[start : start + width] = packed[row * width : (row + 1) * width]
        return gb.Ok(None)


def _meta(rows=ROWS, cols=COLS):
    return gb.GlobalTensorMeta([rows, cols], "I16", 2)


def _compute(memory):
    # split_factor=1 owns the same column block as Shard(1); we pass it on
    # storage below so the legacy interval planner runs.
    tensor = gb.NaiveDTensor(
        _meta(ROWS, COLS), [gb.StridedShard(1, 1)], gb.ArrangedMesh(gt.WorldSize(2))
    )
    return gb.ComputeDTensorsView(
        ["w"], gb.DTensorTable([gb.NamedDTensor("w", tensor)]), memory
    )


def _storage(memory, slots, *, storage_placement=None, rows=ROWS, cols=COLS):
    # One file whose payload holds `slots` row-sharded slots back to back.
    # Passing StridedShard(0, 1) keeps the same storage slots while selecting
    # legacy interval planning for test_legacy_runs coverage.
    mesh = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(gt.ConstantOne(1)), gb.ArrangedMesh(gt.WorldSize(slots))
    )
    place = gb.StridedShard(0, 1) if storage_placement is None else storage_placement
    tensor = gb.NaiveDTensor(_meta(rows, cols), [gb.Replicate(), place], mesh)
    group = gb.DisjointStorageMeshList(
        [
            gb.SlotOuterProductMesh(
                gb.ArrangedMesh(gt.TensorCount(1)), gb.ArrangedMesh(gt.WorldSize(slots))
            )
        ],
        ["w"],
    )
    entries = {gb.TensorComponentPos("w", rank): group for rank in range(slots)}
    layout = gb.PhysicalLayoutTable(
        "safetensors", entries, {gb.TensorComponentPos("w", 0): "memory"}
    )
    events = []
    return gb.StorageDTensorsView(
        ["w"],
        gb.DTensorTable([gb.NamedDTensor("w", tensor)]),
        Memory([0] * rows * cols * 2),
        layout,
        lambda view, rank: gb.Ok(Save(memory, events)),
        lambda view, rank: gb.Ok(Load(memory, events)),
    )


def _global_bytes(rows=ROWS, cols=COLS):
    return np.arange(rows * cols * 2, dtype=np.uint8)


@pytest.mark.parametrize("slots", [1, 2])
@pytest.mark.parametrize("strided", [(True, True), (True, False), (False, True)])
def test_column_rows_save_as_one_tile_per_slot(slots, strided):
    source = Counting(_global_bytes(), strided[0])
    target = Counting([0xA5] * ROWS * COLS * 2, strided[1])
    cv, sv = _compute(source), _storage(target, slots)
    assert type(cv.check_constraints()) is type(sv.check_constraints()) is gb.Ok
    for rank in range(2):
        assert type(gio.rank_save(rank, cv, sv)) is gb.Ok
    # Storage slots are row-major packed, so the saved payload equals the
    # global row-major bytes for any number of row slots.
    np.testing.assert_array_equal(target.data, _global_bytes())
    # One tile per rank per storage slot on every strided side; a side
    # without strided callbacks receives exactly one range per row.
    tiles = 2 * slots
    assert len(source.tiles) == (tiles if strided[0] else 0)
    assert len(target.tiles) == (tiles if strided[1] else 0)
    assert source.ranges == (0 if strided[0] else 2 * ROWS)
    assert target.ranges == (0 if strided[1] else 2 * ROWS)


def test_column_rows_group_into_one_run_per_slot():
    # Two storage slots are contiguous in the payload, so the row offsets stay
    # arithmetic across the boundary; the run must still split at the slot.
    target = Counting([0xA5] * ROWS * COLS * 2, strided=True)
    sv = _storage(target, slots=2)
    assert type(gio.rank_save(0, _compute(Counting(_global_bytes(), True)), sv)) is (
        gb.Ok
    )
    assert [tile[2] for tile in target.tiles] == [(ROWS // 2,), (ROWS // 2,)]
    assert [tile[0] for tile in target.tiles] == [0, ROWS // 2 * COLS * 2]


@pytest.mark.parametrize("strided", [(True, True), (False, False)])
def test_column_rows_load_round_trip(strided):
    stored = Counting(_global_bytes(), strided[0])
    sv = _storage(stored, slots=2)
    for rank in range(2):
        target = Counting([0xA5] * ROWS * COLS * 2, strided[1])
        assert type(gio.rank_load(rank, _compute(target), sv)) is gb.Ok
        expected = np.full(ROWS * COLS * 2, 0xA5, dtype=np.uint8)
        block = slice(rank * COLS, (rank + 1) * COLS)
        expected.reshape(ROWS, -1)[:, block] = _global_bytes().reshape(ROWS, -1)[
            :, block
        ]
        np.testing.assert_array_equal(target.data, expected)


def _custom_compute(memory, placement, rows, cols):
    tensor = gb.NaiveDTensor(
        _meta(rows, cols), [placement], gb.ArrangedMesh(gt.WorldSize(2))
    )
    return gb.ComputeDTensorsView(
        ["w"], gb.DTensorTable([gb.NamedDTensor("w", tensor)]), memory
    )


@pytest.mark.parametrize("slots", [1, 2, 4])
@pytest.mark.parametrize(
    ("placement", "rows", "cols", "tiles_per_slot", "mask_rows"),
    [
        (gb.StridedShard(0, 2), 8, 4, 2, True),
        (gb.StridedShard(1, 2), 6, 8, 2, False),
    ],
)
def test_compact_strided_shard_round_trip(
    slots, placement, rows, cols, tiles_per_slot, mask_rows
):
    nbytes = rows * cols * 2
    source_rank0 = Counting(_global_bytes(rows, cols), True)
    source_rank1 = Counting(_global_bytes(rows, cols), True)
    target = Counting([0xA5] * nbytes, True)
    sv = _storage(target, slots, storage_placement=gb.Shard(0), rows=rows, cols=cols)
    assert (
        type(gio.rank_save(0, _custom_compute(source_rank0, placement, rows, cols), sv))
        is gb.Ok
    )
    assert (
        type(gio.rank_save(1, _custom_compute(source_rank1, placement, rows, cols), sv))
        is gb.Ok
    )
    np.testing.assert_array_equal(target.data, _global_bytes(rows, cols))
    assert source_rank0.ranges == 0 and target.ranges == 0
    assert len(source_rank0.tiles) + len(source_rank1.tiles) >= tiles_per_slot * 2

    loaded = Counting([0xA5] * nbytes, True)
    assert (
        type(gio.rank_load(0, _custom_compute(loaded, placement, rows, cols), sv))
        is gb.Ok
    )
    assert loaded.ranges == 0
    expected = np.full(nbytes, 0xA5, dtype=np.uint8)
    raw = _global_bytes(rows, cols).reshape(rows, cols * 2)
    out = expected.reshape(rows, cols * 2)
    slices = (slice(0, 2), slice(4, 6)) if mask_rows else (slice(0, 4), slice(8, 12))
    for sl in slices:
        if mask_rows:
            out[sl, :] = raw[sl, :]
        else:
            out[:, sl] = raw[:, sl]
    np.testing.assert_array_equal(loaded.data, expected)


def test_compute_strided_exceeding_box_cap_falls_back_to_legacy():
    rows, cols = 160, 4
    nbytes = rows * cols * 2
    placement = gb.StridedShard(0, 80)
    target = Counting([0xA5] * nbytes, True)
    sv = _storage(target, 2, storage_placement=gb.Shard(0), rows=rows, cols=cols)
    s0 = Counting(_global_bytes(rows, cols), True)
    s1 = Counting(_global_bytes(rows, cols), True)
    assert (
        type(gio.rank_save(0, _custom_compute(s0, placement, rows, cols), sv)) is gb.Ok
    )
    assert (
        type(gio.rank_save(1, _custom_compute(s1, placement, rows, cols), sv)) is gb.Ok
    )
    np.testing.assert_array_equal(target.data, _global_bytes(rows, cols))
    loaded = Counting([0xA5] * nbytes, True)
    assert (
        type(gio.rank_load(0, _custom_compute(loaded, placement, rows, cols), sv))
        is gb.Ok
    )
    raw = _global_bytes(rows, cols).reshape(rows, cols * 2)
    got = loaded.data.reshape(rows, cols * 2)
    np.testing.assert_array_equal(got[0::2], raw[0::2])
