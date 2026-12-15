"""Strided operations keep gaps intact, coalesce packed bytes and bound tracing."""

import errno
import inspect
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import safetensors.numpy

import gdtensor.builder as gb
import gdtensor.io as gio
import gdtensor.tag as gt
from gdtensor.access import _strided_method
from gdtensor_conn import iobackend
from gdtensor_conn._geometry import Ownership
from gdtensor_conn._layout import FilePayload, PayloadIndex, SlotPayload
from gdtensor_conn._result import catch
from gdtensor_conn.access import StorageDataAccessor
from gdtensor_conn.coord import ThreadCoordinator
from gdtensor_conn.formats import make_storage_view
from gdtensor_conn.iobackend import FileIO, IoTracer
from tests.support.cache_oracle import storage_schema
from tests.support.oracle import ArrayFabric


@pytest.mark.parametrize("record_events", [True, False])
def test_file_io_strided_resolves_one_fd_and_leaves_peer_bytes_intact(
    tmp_path, monkeypatch, record_events
):
    path = str(tmp_path / "interleaved")
    io = FileIO(IoTracer(record_events=True)) if record_events else FileIO()
    io.create_staging(path, 32)
    lease_fd, lookups = io.fds.lease, []

    def lease(rank, path, mode):
        lookups.append((rank, mode))
        return lease_fd(rank, path, mode)

    monkeypatch.setattr(io.fds, "lease", lease)
    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(
            io._pwrite_strided, 0, path, 0, 2, (2, 4), (16, 4), memoryview(b"a" * 16)
        )
        right = pool.submit(
            io._pwrite_strided, 1, path, 2, 2, (8,), (4,), memoryview(b"b" * 16)
        )
        left.result()
        right.result()
    assert sorted(lookups) == [(0, "w"), (1, "w")]
    assert io.read_all(0, path) == b"aabb" * 8
    out = memoryview(bytearray(16))
    io._pread_strided(1, path, 2, 2, (8,), (4,), out)
    assert out.tobytes() == b"b" * 16
    assert lookups[-1:] == [(1, "r")]
    assert io.tracer.counters == {"pwrite_bytes": 32, "pread_bytes": 16}
    assert io.tracer.op_counts == {"pwrite": 16, "pread": 8}
    assert len(io.tracer.records) == (24 if record_events else 0)
    io.close_rank(0)
    io.close_rank(1)


def test_packed_file_io_coalesces_and_preserves_short_read_error(tmp_path):
    io = FileIO(IoTracer(record_events=True))
    path = str(tmp_path / "packed")
    data = bytearray(range(24))
    io._pwrite_strided(0, path, 3, 2, (2, 6), (12, 2), memoryview(data))
    assert [(event.offset, event.size) for event in io.tracer.records] == [(3, 24)]
    out = memoryview(bytearray(24))
    io._pread_strided(0, path, 3, 2, (12,), (2,), out)
    assert out.tobytes() == data
    assert [(event.offset, event.size) for event in io.tracer.records] == [
        (3, 24),
        (3, 24),
    ]
    with pytest.raises(OSError, match="short read .*: 23 of 24 bytes"):
        io._pread_strided(0, path, 4, 24, (), (), out)
    assert io.tracer.counters["pread_bytes"] == 47
    io.close_rank(0)


@pytest.fixture
def adjacent_slots(tmp_path):
    geometry = Ownership(((8,), (0,), (8,)))
    positions = [gb.TensorComponentPos(f"x{i}", 0) for i in range(2)]
    slots = [SlotPayload(pos, i, geometry, 1, i * 8) for i, pos in enumerate(positions)]
    fp = FilePayload("f", positions[0], slots, [0, 8], 16)
    index = PayloadIndex({"f": fp}, {slot.pos: ("f", slot) for slot in slots})
    lookups = []

    def file_offset(pos):
        lookups.append(pos)
        return gb.Ok(8 * positions.index(pos))

    session = SimpleNamespace(
        rank=0, abspath=lambda path: str(tmp_path / path), get_file_offset=file_offset
    )
    io = FileIO()
    yield StorageDataAccessor(index, io, session), lookups, positions
    io.close_rank(0)


def test_storage_tile_cannot_cross_slots_even_if_file_has_room(adjacent_slots):
    storage, lookups, positions = adjacent_slots
    data = memoryview(bytearray(b"abcd"))
    assert storage._write_strided_from_buffer("f", 4, 2, (2,), (2,), data) == gb.Ok(
        None
    )
    assert lookups == positions[:1]
    for call in (storage._write_strided_from_buffer, storage._read_strided_to_buffer):
        result = call("f", 4, 2, (2,), (4,), data)
        assert isinstance(result, gb.Err)
        assert isinstance(result.value, gb.InvalidArgumentError)
        assert "crosses a slot boundary" in result.value.msg
    assert lookups == positions[:1]


@pytest.mark.parametrize(
    "width,counts,strides",
    [(1, (2,), (-1,)), (-1, (2,), (1,)), (1, (-2,), (1,))],
    ids=["negative-stride", "negative-width", "negative-count"],
)
def test_storage_tile_rejects_negative_geometry(
    tmp_path, adjacent_slots, width, counts, strides
):
    storage, lookups, _ = adjacent_slots
    path = tmp_path / "f"
    original = b"abcdefgh12345678"
    path.write_bytes(original)
    data = memoryview(bytearray(b"xy"))
    for call in (storage._write_strided_from_buffer, storage._read_strided_to_buffer):
        result = call("f", 8, width, counts, strides, data)
        assert type(result) is gb.Err
        assert type(result.value) is gb.InvalidArgumentError
        assert result.value.argument_name == "global_range"
    assert not lookups
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "standard,fast",
    [
        ("read_to_buffer", "_read_strided_to_buffer"),
        ("write_from_buffer", "_write_strided_from_buffer"),
    ],
)
def test_strided_dispatch_respects_range_overrides(monkeypatch, standard, fast):
    def callback(*args):
        return gb.Ok(None)

    index = PayloadIndex({}, {})
    accessor = StorageDataAccessor(index, FileIO())
    assert _strided_method(accessor, fast, standard) == getattr(accessor, fast)

    subclass = type("OverriddenAccessor", (StorageDataAccessor,), {standard: callback})
    assert _strided_method(subclass(index, FileIO()), fast, standard) is None

    with monkeypatch.context() as patch:
        patch.setattr(accessor, standard, callback)
        assert _strided_method(accessor, fast, standard) is None

    monkeypatch.setattr(StorageDataAccessor, standard, callback)
    assert _strided_method(accessor, fast, standard) is None


def _column_shards(root, shape):
    st, layout = storage_schema(["w"])
    st.named_d_tensors[0].d_tensor.global_tensor_meta = gb.GlobalTensorMeta(
        shape, "U8", cast(int, np.int8(1))
    )
    st.named_d_tensors[0].d_tensor.placements = [gb.Replicate(), gb.Replicate()]
    ct = gb.DTensorTable(
        [
            gb.NamedDTensor(
                "w",
                gb.NaiveDTensor(
                    gb.GlobalTensorMeta(shape, "U8", 1),
                    [gb.Shard(1)],
                    gb.ArrangedMesh(gt.WorldSize(2)),
                ),
            )
        ]
    )
    io = FileIO()
    sv = make_storage_view(["w"], st, layout, str(root), io, ThreadCoordinator(2))
    flat = np.arange(int(shape[0]) * 8).reshape(int(shape[0]), 8)
    points = {rank: {"w": flat[:, rank * 4 : rank * 4 + 4].ravel()} for rank in (0, 1)}
    values = {"w": (1 + flat % 251).astype(np.uint8)}
    return sv, io, ArrayFabric(ct, points, values), ArrayFabric(ct, points), values


def _save_both(sv, views):
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [
            pool.submit(gio.rank_save, rank, view, sv)
            for rank, view in enumerate(views)
        ]
        assert [future.result(timeout=10) for future in pending] == [gb.Ok(None)] * 2


def test_numpy_int8_shape_round_trips_all_column_shard_bytes(tmp_path):
    sv, io, source, target, values = _column_shards(tmp_path, [np.int8(64), 8])
    _save_both(sv, [source.view(0), source.view(1)])
    saved = safetensors.numpy.load_file(tmp_path / "model.safetensors")
    np.testing.assert_array_equal(saved["w"], values["w"])
    reads_before = io.tracer.counters.get("pread_bytes", 0)
    for rank in (0, 1):
        assert gio.rank_load(rank, target.view(rank), sv) == gb.Ok(None)
        assert target.buffers[rank]["w"].nbytes == 256
    target.assert_values(values)
    assert io.tracer.counters["pread_bytes"] - reads_before >= 512


def test_negative_shape_is_rejected_before_safetensors_publication(tmp_path):
    names = ["bad", "good"]
    st, layout = storage_schema(names)
    ct = gb.DTensorTable(
        [
            gb.NamedDTensor(
                name,
                gb.NaiveDTensor(
                    gb.GlobalTensorMeta(shape, "U8", 1),
                    [gb.Replicate()],
                    gb.ArrangedMesh(gt.WorldSize(1)),
                ),
            )
            for name, shape in zip(names, ([1, 1, 4], [1, 4]))
        ]
    )
    for src, dst in zip(ct.named_d_tensors, st.named_d_tensors):
        dst.d_tensor.global_tensor_meta.global_shape = list(
            src.d_tensor.global_tensor_meta.global_shape
        )
    values = {
        "bad": np.full((1, 1, 4), 31, np.uint8),
        "good": np.full((1, 4), 37, np.uint8),
    }
    source = ArrayFabric(ct, {0: {name: np.arange(4) for name in names}}, values)
    sv = make_storage_view(names, st, layout, str(tmp_path))
    assert gio.rank_save(0, source.view(0), sv) == gb.Ok(None)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    for table in (ct, st):
        table.named_d_tensors[0].d_tensor.global_tensor_meta.global_shape = [-1, -1, 4]
    results = (
        gio.rank_save(0, source.view(0), sv),
        catch(make_storage_view)(names, st, layout, str(tmp_path)),
    )
    for result in results:
        assert type(result) is gb.Err
        assert type(result.value) is gb.InvalidArgumentError
        assert result.value.argument_name == "global_shape"
        assert "negative dimension" in result.value.msg
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("operation", ["read", "write"])
def test_catch_wrapped_strided_decline_uses_range_callbacks(
    tmp_path, monkeypatch, operation
):
    sv, _, source, target, values = _column_shards(tmp_path, [3, 8])
    cv = source.view(0) if operation == "read" else target.view(0)
    accessor = cv.data_accessor
    callback_name = "read_to_buffer" if operation == "read" else "write_from_buffer"
    fast_name = (
        "_read_strided_to_buffer"
        if operation == "read"
        else "_write_strided_from_buffer"
    )
    callback = getattr(accessor, callback_name)
    tiles, rows = [], []

    @catch
    def decline(key, base, width, counts, strides, buffer):
        tiles.append((key, base, width, counts, strides))
        return NotImplemented

    def range_io(span, transfer):
        rows.append((span.global_tensor_offset, span.size))
        return callback(span, transfer)

    monkeypatch.setattr(accessor, fast_name, decline, raising=False)
    monkeypatch.setattr(accessor, callback_name, range_io)
    _save_both(sv, [cv if operation == "read" else source.view(0), source.view(1)])
    if operation == "write":
        assert gio.rank_load(0, cv, sv) == gb.Ok(None)
        np.testing.assert_array_equal(target.buffers[0]["w"], source.buffers[0]["w"])
    else:
        saved = safetensors.numpy.load_file(tmp_path / "model.safetensors")
        np.testing.assert_array_equal(saved["w"], values["w"])
    assert tiles == [("w", 0, 4, (3,), (8,))]
    assert rows == [(0, 4), (8, 4), (16, 4)]


def test_rank_load_keeps_fd_leased_when_another_load_finishes(tmp_path, monkeypatch):
    sv, _, source, first, _ = _column_shards(tmp_path, [3, 8])
    _save_both(sv, [source.view(0), source.view(1)])
    second = ArrayFabric(first.table, first.points)
    entered, resume = Event(), Event()
    paused_fds = []
    pread = iobackend._pread_all
    caller = current_thread()

    def pause_second_row(fd, offset, size):
        if current_thread() is caller or size != 4:
            return pread(fd, offset, size)
        paused_fds.append(fd)
        if len(paused_fds) == 2:
            entered.set()
            assert resume.wait(10)
        return pread(fd, offset, size)

    monkeypatch.setattr(iobackend, "_pread_all", pause_second_row)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(gio.rank_load, 0, first.view(0), sv)
        try:
            assert entered.wait(10)
            assert gio.rank_load(0, second.view(0), sv) == gb.Ok(None)
            os.fstat(paused_fds[-1])
        finally:
            resume.set()
        assert pending.result(timeout=10) == gb.Ok(None)
    assert len(paused_fds) == 3 and len(set(paused_fds)) == 1
    _assert_fd_closed(paused_fds[0])
    np.testing.assert_array_equal(first.buffers[0]["w"], source.buffers[0]["w"])
    np.testing.assert_array_equal(second.buffers[0]["w"], source.buffers[0]["w"])


def _assert_fd_closed(fd):
    with pytest.raises(OSError) as exc:
        os.fstat(fd)
    assert exc.value.errno == errno.EBADF


def test_strided_write_lease_defers_close_and_fsync(tmp_path, monkeypatch):
    path = str(tmp_path / "leased")
    io = FileIO()
    io.create_staging(path, 8)
    entered, resume = Event(), Event()
    paused_fds, synced_fds = [], []
    pwrite, fsync = iobackend.pwrite_all, os.fsync

    def pause_second_row(fd, data, offset):
        if offset == 4:
            paused_fds.append(fd)
            entered.set()
            assert resume.wait(10)
        pwrite(fd, data, offset)

    def track_sync(fd):
        synced_fds.append(fd)
        fsync(fd)

    monkeypatch.setattr(iobackend, "pwrite_all", pause_second_row)
    monkeypatch.setattr(os, "fsync", track_sync)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            io._pwrite_strided, 0, path, 0, 2, (2,), (4,), memoryview(b"abcd")
        )
        try:
            assert entered.wait(10)
            io.fds.close_path(path)
            assert synced_fds == []
            fresh = _write_peer_rows(io, path)
            assert fresh != paused_fds[0]
            assert synced_fds == [fresh]
        finally:
            resume.set()
        pending.result(timeout=10)
    assert synced_fds == [fresh, paused_fds[0]]
    _assert_fd_closed(paused_fds[0])
    assert io.read_all(0, path) == b"abwxcdyz"


def _write_peer_rows(io, path):
    with io.fds.lease(0, path, "w") as fd:
        io._pwrite_strided(0, path, 2, 2, (2,), (4,), memoryview(b"wxyz"))
    io.close_rank(0)
    return fd


def test_deferred_write_close_error_still_closes_fd(tmp_path, monkeypatch):
    io = FileIO()
    path = str(tmp_path / "leased")

    def fail_sync(fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="fsync failed"):
        with io.fds.lease(0, path, "w") as fd:
            io.fds.close_path(path)
            os.fstat(fd)
    _assert_fd_closed(fd)


@pytest.mark.parametrize("operation", ["save", "load"])
def test_compact_plan_rejects_whole_tensor_omission(tmp_path, monkeypatch, operation):
    sv, _, source, _, _ = _column_shards(tmp_path, [3, 8])
    cv = source.view(0)
    executor = getattr(gio, f"rank_{operation}")
    planner_entry = gio.prepare_rank_load if operation == "load" else executor
    module = inspect.getmodule(inspect.unwrap(planner_entry))
    name = f"_plan_{operation}_compact"
    plan_for_rank = getattr(module, name)
    empty = plan_for_rank(2, cv, sv)
    assert empty.legacy is None and not empty.transfers
    monkeypatch.setattr(module, name, lambda rank, compute, storage: empty)
    result = executor(0, cv, sv)
    assert type(result) is gb.Err
    assert type(result.value) is gb.CheckFailedError
    assert "compute w: plan covers 0 of 12 elements" in result.value.msg


@pytest.mark.parametrize("operation", ["save", "load"])
@pytest.mark.parametrize("same_ids", [False, True])
def test_compact_plan_rejects_unhashable_tensor_ids(tmp_path, operation, same_ids):
    sv, _, source, _, _ = _column_shards(tmp_path, [3, 8])
    cv = source.view(0)
    cv.tensor_ids[:] = [cast(str, ["bad"])]
    if same_ids:
        sv.tensor_ids[:] = cv.tensor_ids
    result = getattr(gio, f"rank_{operation}")(0, cv, sv)
    assert type(result) is gb.Err
    assert type(result.value) is gb.InvalidArgumentError
    assert result.value.argument_name == "tensor_ids"
    assert ("must be strings" if same_ids else "tensor_ids differ") in result.value.msg


def test_compact_save_reports_replicated_storage_overlap_coordinates(tmp_path):
    _, _, source, _, _ = _column_shards(tmp_path, [3, 8])
    st, _ = storage_schema(["w"])
    dt = st.named_d_tensors[0].d_tensor
    dt.global_tensor_meta = gb.GlobalTensorMeta([3, 8], "U8", 1)
    dt.mesh = gb.SlotOuterProductMesh(
        gb.ArrangedMesh(gt.ConstantOne(1)), gb.ArrangedMesh(gt.WorldSize(2))
    )
    dt.placements = [gb.Replicate(), gb.Replicate()]
    entries, paths = {}, {}
    for rank in (0, 1):
        pos = gb.TensorComponentPos("w", rank)
        mesh = gb.SlotOuterProductMesh(
            gb.ArrangedMesh(gt.TensorCount(1)), gb.LiteralMesh([rank], gt.WorldSize(2))
        )
        entries[pos] = gb.DisjointStorageMeshList([mesh], ["w"])
        paths[pos] = f"rank-{rank}.safetensors"
    layout = gb.PhysicalLayoutTable("safetensors", entries, paths)
    sv = make_storage_view(["w"], st, layout, str(tmp_path))
    result = gio.rank_save(1, source.view(1), sv)
    assert type(result) is gb.Err
    assert type(result.value) is gb.CheckFailedError
    assert (
        "compute w: overlap [4, 8] / [4, 8] from replicated storage" in result.value.msg
    )
    assert not list(tmp_path.iterdir())


def test_file_io_coalesced_pread_and_short_read(tmp_path):
    io = FileIO()
    path = str(tmp_path / "coalesced")
    raw = bytearray(range(96))
    with open(path, "wb") as handle:
        handle.write(raw)
    out = memoryview(bytearray(32))
    # 8 rows x 4 bytes starting at offset 2, row stride 12 -> span 88 bytes (ratio 2.75x).
    io._pread_strided(0, path, 2, 4, (8,), (12,), out)
    expected = b"".join(raw[2 + i * 12 : 6 + i * 12] for i in range(8))
    assert out.tobytes() == expected
    assert io.tracer.counters == {"pread_bytes": 32}
    assert io.tracer.op_counts == {"pread": 8}

    # Short read when trailing row exceeds EOF still raises exact short read.
    with pytest.raises(OSError, match="short read .*: 10 of 12 bytes"):
        io._pread_strided(0, path, 6, 12, (8,), (16,), memoryview(bytearray(96)))
    # Contiguous preadv short read reports total bytes read up to EOF.
    with pytest.raises(OSError, match="short read .*: 90 of 96 bytes"):
        io._pread_strided(0, path, 6, 12, (8,), (12,), memoryview(bytearray(96)))
    io.close_rank(0)


def _optimizer_tile_accessor(kind, mapping, raw, loading):
    import torch
    from gdcp import DataAccessorRequest
    from gdcp.adapters import _megatron_optimizer as opt
    from gdcp.state import RankContext

    tensor = raw.view(torch.float32)
    n = tensor.numel()
    fields = {"w": opt.OptimizerField("w", "exp_avg", n, n, n)}
    owner = SimpleNamespace(
        ctx=RankContext(0, 1),
        transports={"dense": (None, torch.device("cpu"))},
        _coordinates=lambda domain: (0, 0, 1),
        has_aliased=False,
        is_alias=lambda field: False,
        verify_key=lambda key: (),
        local={"w": SimpleNamespace(fields={"exp_avg": tensor})},
        transfers=lambda *args: [opt.Transfer("w", 0, 0, 0, 0, n)],
        target=lambda field: tensor,
    )
    request = DataAccessorRequest(
        "optimizer",
        "load" if loading else "save",
        {},
        {},
        mapping.local_offset,
        mapping.local_tile,
    )
    cls = getattr(opt, kind + "MegatronOptimizerAccessor")
    accessor = cls(owner, fields, request, global_fields=fields)
    accessor._gdcp_prepare_order(["w"])
    accessor._gdcp_arm()
    return accessor


def _count_tile_calls(accessor, loading, calls, scalar):
    from unittest.mock import Mock

    fast, slow = (
        ("_write_strided_from_buffer", "write_from_buffer")
        if loading
        else ("_read_strided_to_buffer", "read_to_buffer")
    )
    for name in (fast, slow):
        counter = Mock(wraps=getattr(accessor, name))
        setattr(accessor, name, counter if not (scalar and name == fast) else None)
        calls.append(counter)


@pytest.mark.parametrize("kind", ["torch", "Replicated", "Streaming"])
@pytest.mark.parametrize("scalar", [True, False], ids=["ranges", "tiles"])
def test_column_shard_accessor_roundtrip_counts(tmp_path, kind, scalar):
    torch = pytest.importorskip("torch")
    from dataclasses import replace
    from gdcp.adapters.torch_access import TorchAccessor
    from gdtensor.builder import Ok

    rows = 257
    disk, _, original, _, values = _column_shards(tmp_path, [rows, 8])
    expected = values["w"]
    for loading in (False, True):
        calls, views, local = [], [], []
        for rank in range(2):
            data = expected[:, rank * 4 : (rank + 1) * 4].copy().ravel()
            raw = torch.from_numpy(np.zeros_like(data) if loading else data)
            owned = [(8 * i + rank * 4, 8 * i + rank * 4 + 4) for i in range(rows)]
            mapping = TorchAccessor({"w": raw}, {}, {"w": owned})
            accessor = (
                mapping
                if kind == "torch"
                else _optimizer_tile_accessor(kind, mapping, raw, loading)
            )
            _count_tile_calls(accessor, loading, calls, scalar)
            views.append(replace(original.view(rank), data_accessor=accessor))
            local.append(raw.numpy().reshape(rows, 4))
        if loading:
            assert [
                gio.rank_load(rank, view, disk) for rank, view in enumerate(views)
            ] == [Ok(None)] * 2
        else:
            _save_both(disk, views)
        for view in views:
            view.data_accessor.finish()
        assert [spy.call_count for spy in calls] == (
            [0, rows] if scalar else [1, 0]
        ) * 2
        np.testing.assert_array_equal(np.concatenate(local, axis=1), expected)
        np.testing.assert_array_equal(
            safetensors.numpy.load_file(tmp_path / "model.safetensors")["w"], expected
        )


def _fake_preadv(fd, buffers, offset):
    (view,) = buffers
    data = os.pread(fd, len(view), offset)
    view[: len(data)] = data
    return len(data)


@pytest.mark.parametrize("short", [0, 7, (1 << 20) + 8])
def test_large_tile_split_counts_one_logical_read(tmp_path, monkeypatch, short):
    size = (2 << 20) + 1
    path = tmp_path / "split"
    data = (bytes(range(251)) * (size // 251 + 1))[: size - short]
    path.write_bytes(b"pad" + data)
    calls = []

    def read(fd, buffers, offset):
        calls.append((current_thread(), offset))
        return _fake_preadv(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", read, raising=False)
    io = FileIO(IoTracer(record_events=True))
    out = memoryview(bytearray(size))
    args = (0, str(path), 3, size, (), (), out)
    if short:
        with pytest.raises(OSError, match=f"@3: {len(data)} of {size} bytes"):
            io._pread_strided(*args)
    else:
        io._pread_strided(*args)
    io.close_rank(0)
    assert out[: len(data)] == data
    assert len({thread for thread, _ in calls}) == 2
    assert (current_thread(), 3) in calls
    assert io.tracer.op_counts == {"pread": 1}
    assert [(r.offset, r.size) for r in io.tracer.records] == [(3, len(data))]


@pytest.mark.parametrize("fail_worker", [True, False])
def test_split_joins_before_lease_release(tmp_path, monkeypatch, fail_worker):
    size = 2 << 20
    path = str(tmp_path / "split")
    io = FileIO()
    io.create_staging(path, size)
    started, failed, drained = Event(), Event(), []

    def read(fd, buffers, offset):
        if bool(offset) == fail_worker:
            assert started.wait(5)
            io.close_rank(0)
            failed.set()
            raise OSError("tile failed")
        started.set()
        assert failed.wait(5)
        os.fstat(fd)
        drained.append(fd)
        return len(buffers[0])

    monkeypatch.setattr(os, "preadv", read, raising=False)
    with pytest.raises(OSError, match="tile failed"):
        io._pread_strided(0, path, 0, size, (), (), memoryview(bytearray(size)))
    (fd,) = drained
    _assert_fd_closed(fd)


def test_sequential_advice_only_on_forward_tiles(tmp_path, monkeypatch):
    size = 2 << 20
    path = str(tmp_path / "advise")
    io = FileIO()
    io.create_staging(path, 3 * size)
    calls = []

    def advise(fd, start, length, mode):
        calls.append(mode)
        raise OSError("unsupported")

    monkeypatch.setattr(os, "posix_fadvise", advise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_SEQUENTIAL", 2, raising=False)
    monkeypatch.setattr(os, "preadv", _fake_preadv, raising=False)
    io.pwrite(0, path, 0, b"hello")
    io.pread(0, path, size, 1)
    out = memoryview(bytearray(size))
    for offset in (size, 0):
        io._pread_strided(0, path, offset, size, (), (), out)
    assert calls == []
    io._pread_strided(0, path, size, size, (), (), out)
    assert calls == [2]
    monkeypatch.delattr(os, "posix_fadvise")
    io._pread_strided(0, path, 2 * size, size, (), (), out)
    monkeypatch.delattr(os, "preadv")
    io._pread_strided(0, path, 0, size, (), (), out)
    assert out[:5] == b"hello"
    io.close_rank(0)
