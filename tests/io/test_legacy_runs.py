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


def _meta():
    return gb.GlobalTensorMeta([ROWS, COLS], "I16", 2)


def _compute(memory):
    # split_factor=1 owns the same column block as Shard(1), but the
    # StridedShard placement selects the interval planner (one range per row).
    tensor = gb.NaiveDTensor(
        _meta(), [gb.StridedShard(1, 1)], gb.ArrangedMesh(gt.WorldSize(2))
    )
    return gb.ComputeDTensorsView(
        ["w"], gb.DTensorTable([gb.NamedDTensor("w", tensor)]), memory
    )


def _storage(memory, slots):
    # One file whose payload holds `slots` row-sharded slots back to back.
    mesh = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(gt.ConstantOne(1)), gb.ArrangedMesh(gt.WorldSize(slots))
    )
    tensor = gb.NaiveDTensor(_meta(), [gb.Replicate(), gb.Shard(0)], mesh)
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
        Memory([0] * ROWS * COLS * 2),
        layout,
        lambda view, rank: gb.Ok(Save(memory, events)),
        lambda view, rank: gb.Ok(Load(memory, events)),
    )


def _global_bytes():
    return np.arange(ROWS * COLS * 2, dtype=np.uint8)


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
