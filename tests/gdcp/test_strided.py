"""GDCP v1 strided ownership and packed torch byte access regression tests."""

import os
from types import SimpleNamespace

import pytest

from tests.support.gdcp_launch import NCCL_BACKENDS

import gdtensor.builder as gb
from gdtensor.builder import (
    ArrangedMesh,
    GlobalTensorMeta,
    NaiveDTensor,
    NamedDTensor,
    StridedShard,
)
from gdtensor.tag import WorldSize
from gdtensor_conn._geometry import owned_intervals


def test_realistic_strided_runs_are_merged():
    value = NamedDTensor(
        "weight",
        NaiveDTensor(
            GlobalTensorMeta([150_000, 4096], "BF16", 2),
            [StridedShard(0, 3)],
            ArrangedMesh(WorldSize(8)),
        ),
    )
    # Three wide contiguous runs per rank, independent of the 150k row count.
    assert [len(owned_intervals(value, "compute", rank)) for rank in range(8)] == [
        3
    ] * 8


def test_packed_accessor_maps_disjoint_runs_and_partial_elements():
    torch = pytest.importorskip("torch")
    from gdcp.adapters.torch_access import TorchAccessor

    values = torch.tensor([0, 1, 4, 5], dtype=torch.int64)
    accessor = TorchAccessor({"x": values}, {}, {"x": [(0, 2), (4, 6)]})
    rng = SimpleNamespace(global_tensor_id="x", global_tensor_offset=4 * 8 + 1, size=7)
    actual = accessor._buffer(rng, "read")
    assert actual.tolist() == values.view(torch.uint8)[17:24].tolist()
    rng.global_tensor_offset, rng.size = 8, 24
    with pytest.raises(ValueError, match="outside the local shard"):
        accessor._buffer(rng, "read")
    accessor.finish()


def test_private_placement_roundtrip():
    pytest.importorskip("torch")
    from gdcp.adapters.torch_placements import (
        decode_placements,
        encode_placements,
        strided_shard,
    )
    from torch.distributed.tensor import Replicate, Shard

    original = (Shard(0), strided_shard(0, split_factor=3), Replicate())
    assert decode_placements(encode_placements(original)) == original


@pytest.mark.parametrize("backend", ("gloo", *NCCL_BACKENDS))
def test_real_fsdp2_strided_all_formats(tmp_path, backend):
    if not os.environ.get("GDTENSOR_TORCH_TESTS"):
        pytest.skip("set GDTENSOR_TORCH_TESTS=1")
    torch = pytest.importorskip("torch")
    if backend != "gloo" and (
        torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available()
    ):
        pytest.skip("requires four CUDA devices and NCCL")
    from tests.support.gdcp_launch import run_fsdp2

    output = run_fsdp2(4, "strided", tmp_path, "--backend", backend)
    assert output.count("general strided PASS") == 4


@pytest.mark.parametrize("backend", ("gloo", *NCCL_BACKENDS))
def test_real_fsdp2_strided_cross_world(tmp_path, backend):
    if not os.environ.get("GDTENSOR_TORCH_TESTS"):
        pytest.skip("set GDTENSOR_TORCH_TESTS=1")
    torch = pytest.importorskip("torch")
    if backend != "gloo" and (
        torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available()
    ):
        pytest.skip("requires four CUDA devices and NCCL")
    from tests.support.gdcp_launch import run_fsdp2

    run_fsdp2(4, "strided_save", tmp_path, "--backend", backend)
    for world in (2, 3):
        run_fsdp2(world, "strided_load", tmp_path, "--backend", backend)


def _column_accessor(torch, rows=6, cols=8, width=3, start=2):
    # Rank-local column block [start, start + width) of a rows x cols I16 tensor.
    full = torch.arange(rows * cols, dtype=torch.int16).reshape(rows, cols)
    local = full[:, start : start + width].contiguous()
    owned = [(r * cols + start, r * cols + start + width) for r in range(rows)]
    from gdcp.adapters.torch_access import TorchAccessor

    return full, local, TorchAccessor({"w": local}, {}, {"w": owned})


def test_torch_accessor_strided_read_matches_row_reads():
    torch = pytest.importorskip("torch")
    full, local, accessor = _column_accessor(torch)
    item, cols, width = 2, 8, 3
    buffer = memoryview(bytearray(6 * width * item))
    result = accessor._read_strided_to_buffer(
        "w", 2 * item, width * item, (6,), (cols * item,), buffer
    )
    assert type(result) is gb.Ok
    packed = torch.frombuffer(buffer, dtype=torch.int16).reshape(6, width)
    assert torch.equal(packed, full[:, 2:5])
    accessor.finish()


def test_torch_accessor_strided_write_fills_local_shard():
    torch = pytest.importorskip("torch")
    full, local, accessor = _column_accessor(torch)
    local.zero_()
    item, cols, width = 2, 8, 3
    source = full[:, 2:5].contiguous().view(torch.uint8).numpy().tobytes()
    result = accessor._write_strided_from_buffer(
        "w", 2 * item, width * item, (6,), (cols * item,), memoryview(bytearray(source))
    )
    assert type(result) is gb.Ok
    accessor.finish()
    assert torch.equal(local, full[:, 2:5])


def test_torch_accessor_declines_tiles_outside_its_shard():
    torch = pytest.importorskip("torch")
    _, _, accessor = _column_accessor(torch)
    buffer = memoryview(bytearray(6 * 4 * 2))
    # Four columns per row exceed the three owned columns: decline, untouched.
    result = accessor._read_strided_to_buffer("w", 4, 8, (6,), (16,), buffer)
    assert result is NotImplemented
    assert bytes(buffer) == bytes(len(buffer))


def test_group_name_tolerates_unnamed_process_group_wrappers():
    pytest.importorskip("torch")
    from gdcp.adapters._megatron_optimizer import _group_name

    class Unnamed:
        @property
        def group_name(self):
            raise RuntimeError("ProcessGroup name not set")

    class Wrapper(Unnamed):
        group = SimpleNamespace(group_name="pg7")

    assert _group_name(Wrapper()) == "pg7"
    assert _group_name(Unnamed()) is None
    assert _group_name(SimpleNamespace(group_name="pg1")) == "pg1"
    assert _group_name(object()) is None


def test_packed_digest_equals_interval_digest():
    torch = pytest.importorskip("torch")
    from hashlib import sha256

    from gdcp.adapters.access_checks import owned_digest

    _, local, accessor = _column_accessor(torch)
    ownership = tuple(
        (start, end) for start, end in zip(accessor.runs["w"][0], accessor.runs["w"][1])
    )
    request = SimpleNamespace(ownership={"w": ownership})
    fast = SimpleNamespace(
        source_accessor=accessor, accessor=accessor, data_request=request
    )

    class _IntervalOnlyAccessor(type(accessor)):
        def packed_digest(self, key, digest, nbytes):
            return False

    slow_accessor = _IntervalOnlyAccessor(accessor.tensors, {}, accessor.intervals)
    slow = SimpleNamespace(
        source_accessor=slow_accessor, accessor=slow_accessor, data_request=request
    )
    expected = sha256(local.contiguous().view(torch.uint8).numpy().tobytes()).digest()
    assert owned_digest(fast, "w") == owned_digest(slow, "w") == expected


def test_lazy_ownership_matches_materialized_intervals():
    pytest.importorskip("torch")
    from gdcp.adapters._torch_runtime import _LazyOwnership, _ownership_entry

    dense = NamedDTensor(
        "col",
        NaiveDTensor(
            GlobalTensorMeta([6, 8], "I16", 2),
            [gb.Shard(1)],
            ArrangedMesh(WorldSize(2)),
        ),
    )
    strided = NamedDTensor(
        "glu",
        NaiveDTensor(
            GlobalTensorMeta([8, 4], "I16", 2),
            [StridedShard(0, 2)],
            ArrangedMesh(WorldSize(2)),
        ),
    )
    empty = NamedDTensor(
        "off",
        NaiveDTensor(
            GlobalTensorMeta([8, 4], "I16", 2),
            [gb.Shard(0)],
            gb.LiteralMesh([0], WorldSize(2)),
        ),
    )
    table = [dense, strided, empty]
    entries = {}
    for named in table:
        _, axes_key, nbytes = _ownership_entry(named, 1)
        entries[named.global_tensor_id] = (
            named,
            named.d_tensor.global_tensor_meta.itemsize,
            axes_key,
            nbytes,
        )
    lazy = _LazyOwnership(entries, 1)
    assert set(lazy) == {"col", "glu", "off"}
    assert len(lazy) == 3
    assert "col" in lazy and "missing" not in lazy
    assert lazy.has_owned("col") and lazy.has_owned("glu") and not lazy.has_owned("off")
    assert lazy.nbytes("col") == 6 * 4 * 2
    assert lazy.nbytes("glu") == 4 * 4 * 2
    assert lazy.nbytes("off") == 0
    for named in table:
        tid = named.global_tensor_id
        iv = owned_intervals(named, "compute", 1)
        isz = named.d_tensor.global_tensor_meta.itemsize
        expected = tuple((int(a) * isz, int(b) * isz) for a, b in iv)
        assert lazy[tid] == expected


def test_torch_accessor_plain_tensor_box_round_trip():
    torch = pytest.importorskip("torch")
    from gdcp.adapters.torch_access import TorchAccessor

    full = torch.arange(48, dtype=torch.int16).reshape(6, 8)
    local = full[:, 2:6].contiguous()
    accessor = TorchAccessor({"w": local}, {"w": ((6, 8), (0, 2), (6, 6))}, {})
    assert accessor.local_offset("w", (2 * 8 + 3) * 2, 2) == (2 * 4 + 1) * 2
    buf = memoryview(bytearray(6 * 4 * 2))
    assert type(accessor._read_strided_to_buffer("w", 4, 8, (6,), (16,), buf)) is gb.Ok
    got = torch.frombuffer(buf, dtype=torch.int16).reshape(6, 4)
    assert torch.equal(got, full[:, 2:6])
    accessor.finish()

    local.zero_()
    assert (
        type(accessor._write_strided_from_buffer("w", 4, 8, (6,), (16,), buf)) is gb.Ok
    )
    accessor.finish()
    assert torch.equal(local, full[:, 2:6])

    with pytest.raises(ValueError, match="planned shard shape"):
        TorchAccessor({"w": local[:-1]}, {"w": ((6, 8), (0, 2), (6, 6))}, {})


def test_owned_digests_batched_matches_owned_digest():
    torch = pytest.importorskip("torch")
    from gdcp.adapters.access_checks import owned_digest, owned_digests_batched
    from gdcp.adapters.torch_access import TorchAccessor

    a = torch.arange(24, dtype=torch.int16).reshape(6, 4)
    b = torch.arange(32, dtype=torch.float32).reshape(8, 4).t()
    acc = TorchAccessor({"a": a, "b": b}, {}, {})
    req = SimpleNamespace(
        ownership={
            "a": ((0, a.numel() * 2),),
            "b": ((0, b.numel() * 4),),
        }
    )
    comp = SimpleNamespace(source_accessor=acc, accessor=acc, data_request=req)

    class _Slow(TorchAccessor):
        def packed_digest(self, key, digest, nbytes):
            return False

    slow_acc = _Slow({"a": a}, {}, {"a": ((0, a.numel()),)})
    slow_comp = SimpleNamespace(
        source_accessor=slow_acc, accessor=slow_acc, data_request=req
    )
    items = [
        ("k_a", comp, "a", a.numel() * 2),
        ("k_b", comp, "b", b.numel() * 4),
        ("k_s", slow_comp, "a", a.numel() * 2),
    ]
    batched = owned_digests_batched(items)
    assert batched["k_a"] == owned_digest(comp, "a")
    assert batched["k_b"] == owned_digest(comp, "b")
    assert batched["k_s"] == owned_digest(slow_comp, "a")


def _write_zip_record(entries, *, compress=None, comment=b""):
    import io
    import zipfile

    compression = zipfile.ZIP_STORED if compress is None else compress
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        for name, data in entries:
            zf.writestr(name, data)
        if comment:
            zf.comment = comment
    return buf.getvalue()


def test_fast_payload_record_matches_zipfile_and_falls_back(tmp_path):
    pytest.importorskip("torch")
    import zipfile
    from gdcp.adapters import dcp

    rec_a = _write_zip_record([("m/data/0", b"0123456789"), ("m/data.pkl", b"p")])
    many = [(f"m/extra/{i}", b"x") for i in range(90)] + [("m/data/0", b"abcdef")]
    rec_b = _write_zip_record(many)
    rec_comment = _write_zip_record([("m/data/0", b"xyz")], comment=b"zip-comment")
    rec_deflate = _write_zip_record(
        [("m/data/0", b"compressed-data")], compress=zipfile.ZIP_DEFLATED
    )
    blob = b"hdr" + rec_a + rec_b + rec_comment + rec_deflate
    path = tmp_path / "records.distcp"
    path.write_bytes(blob)

    off_a = 3
    off_b = off_a + len(rec_a)
    off_comment = off_b + len(rec_b)
    off_deflate = off_comment + len(rec_comment)
    with open(path, "rb") as handle:
        fd = handle.fileno()
        for off, raw in ((off_a, rec_a), (off_b, rec_b)):
            expected = dcp._payload_record(dcp._Window(handle, off, len(raw)))
            assert dcp._fast_payload_record(fd, off, len(raw)) == expected
        assert dcp._fast_payload_record(fd, off_comment, len(rec_comment)) is None
        assert dcp._fast_payload_record(fd, off_deflate, len(rec_deflate)) is None
        assert dcp._fast_payload_record(fd, off_a, 10) is None

    rec_c = SimpleNamespace(
        relative_path="records.distcp", offset=off_comment, length=len(rec_comment)
    )
    off = dcp._record_payload(tmp_path, rec_c, 3, "m")
    with open(path, "rb") as handle:
        exp_off, _ = dcp._payload_record(
            dcp._Window(handle, off_comment, len(rec_comment))
        )
    assert off == off_comment + exp_off

    rec_d = SimpleNamespace(
        relative_path="records.distcp", offset=off_deflate, length=len(rec_deflate)
    )
    with pytest.raises(ValueError, match="uncompressed storage"):
        dcp._record_payload(tmp_path, rec_d, 15, "m")


def test_dcp_prepare_offsets_and_pinned_view_bounds(tmp_path):
    torch = pytest.importorskip("torch")
    from gdcp.adapters import dcp
    from gdcp.adapters.torch_access import TorchAccessor

    rec_a = _write_zip_record([("a/data/0", b"abcdefgh"), ("a/data.pkl", b"p")])
    rec_b = _write_zip_record([("b/data/0", b"01234567"), ("b/data.pkl", b"q")])
    (tmp_path / "f0.distcp").write_bytes(rec_a)
    (tmp_path / "f1.distcp").write_bytes(rec_b)
    record_a = SimpleNamespace(relative_path="f0.distcp", offset=0, length=len(rec_a))
    record_b = SimpleNamespace(relative_path="f1.distcp", offset=0, length=len(rec_b))
    with (
        open(tmp_path / "f0.distcp", "rb") as ha,
        open(tmp_path / "f1.distcp", "rb") as hb,
    ):
        exp_a = dcp._record_payload_from_handle(ha, record_a, 8, "a")
        exp_b = dcp._record_payload_from_handle(hb, record_b, 8, "b")

    pos_a = gb.TensorComponentPos("a", 0)
    pos_b = gb.TensorComponentPos("b", 0)
    pos_bad = gb.TensorComponentPos("missing_file", 0)
    slot_a = SimpleNamespace(box=((4,), (0,), (4,)), nbytes=8)
    slot_b = SimpleNamespace(box=((4,), (0,), (4,)), nbytes=8)
    slot_bad = SimpleNamespace(box=((4,), (0,), (4,)), nbytes=8)
    index = SimpleNamespace(
        named={"a": None, "b": None, "missing_file": None},
        scalars=set(),
        chunks={
            "a": {((0,), (4,))},
            "b": {((0,), (4,))},
            "missing_file": {((0,), (4,))},
        },
        records={
            dcp.MetadataIndex("a", torch.Size((0,))): record_a,
            dcp.MetadataIndex("b", torch.Size((0,))): record_b,
            dcp.MetadataIndex("missing_file", torch.Size((0,))): SimpleNamespace(
                relative_path="absent.distcp", offset=0, length=10
            ),
        },
    )
    by_path = {
        "f0.distcp": [(pos_a, slot_a)],
        "f1.distcp": [(pos_b, slot_b)],
        "absent.distcp": [(pos_bad, slot_bad)],
    }
    results = dcp._run_prepare_files(tmp_path, index, by_path)
    resolved = {}
    errors = {}
    for ok_map, err_map in results:
        resolved.update(ok_map)
        errors.update(err_map)
    assert resolved == {pos_a: exp_a, pos_b: exp_b}
    assert isinstance(errors[pos_bad], FileNotFoundError)

    acc = TorchAccessor({"w": torch.arange(4, dtype=torch.int16)}, {}, {})
    assert acc._pinned_view(torch.empty(0, dtype=torch.float32)) is None
    acc.finish()
    assert acc._pinned is None


def _writer_model():
    import gdtensor.builder as gb
    from tests.support.setup_plans import Trace, compute_view

    cells = gb.ReshapedMesh(gb.ArrangedMesh(WorldSize(8)), [2, 4])
    layouts = [
        ("q_proj", (256, 64), gb.Shard(0)),
        ("o_proj", (256, 64), gb.Shard(1)),
        ("linear_fc1", (512, 64), gb.StridedShard(0, 2)),
        ("linear_fc2", (256, 64), gb.Shard(1)),
    ]
    tensors = [
        (f"layer.{i}.{name}", shape, placement)
        for i in range(4)
        for name, shape, placement in layouts
    ]
    tensors += [("embedding", (117, 64), gb.Shard(0)), ("norm", (64,), gb.Replicate())]
    rows = [
        gb.NamedDTensor(
            key,
            gb.NaiveDTensor(
                gb.GlobalTensorMeta(list(shape), "F32", 4),
                [gb.Replicate(), placement],
                cells,
            ),
        )
        for key, shape, placement in tensors
    ]
    return compute_view(gb.DTensorTable(rows), Trace())


def _rank_transfer_counts(view, disk):
    from dataclasses import replace
    from gdtensor.builder import Ok
    from gdtensor.io import rank_save
    from tests.support.setup_plans import Trace

    class Counter(Trace):
        def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
            self.ranges.append((key, len(buffer)))
            return Ok(None)

    counts = []
    for rank in range(8):
        counter = Counter()
        assert rank_save(rank, replace(view, data_accessor=counter), disk) == Ok(None)
        counts.append(len(counter.ranges))
    return counts


def test_eight_rank_writer_agreement_and_byte_balance():
    from gdcp._megatron_writers import balanced_save_view
    from gdcp.policy import PerRankPolicy
    from gdtensor_conn._geometry import participants_of
    from tests.support.setup_plans import Trace, storage_view

    original = _writer_model()
    table, layout = PerRankPolicy().plan(
        SimpleNamespace(table=original.d_tensor_table), 8
    )
    tables = [
        balanced_save_view(_writer_model(), 8, table).d_tensor_table for _ in range(8)
    ]
    assert all(t == tables[0] for t in tables)
    loads = [0] * 8
    for row in tables[0].named_d_tensors:
        ranks = participants_of(row, "compute")
        if row.global_tensor_id == "norm":
            assert len(ranks) == 1
        else:
            assert sorted(rank % 4 for rank in ranks) == list(range(4))
        for rank in ranks:
            runs = owned_intervals(row, "compute", rank)
            loads[rank] += int((runs[:, 1] - runs[:, 0]).sum()) * 4
    assert max(loads) / min(loads) < 1.25
    disk = storage_view(table, layout, Trace())
    rotated = _rank_transfer_counts(original, disk)
    balanced = _rank_transfer_counts(balanced_save_view(original, 8, table), disk)
    assert sum(rotated) == sum(balanced)
    # Column-aligned disk chunks keep each TP shard's transfer count small.
    assert max(balanced) <= max(rotated)
    assert max(balanced) - min(balanced) <= 2


def test_executor_rejects_non_none_ok_from_strided_accessor():
    from dataclasses import replace
    from gdcp.policy import PerRankPolicy
    from gdtensor.builder import Err, Ok
    from gdtensor.io import rank_save
    from tests.support.setup_plans import Trace, storage_view

    original = _writer_model()
    table, layout = PerRankPolicy().plan(
        SimpleNamespace(table=original.d_tensor_table), 8
    )
    disk = storage_view(table, layout, Trace())

    class BadOkReader(Trace):
        def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
            return Ok(False)

    result = rank_save(0, replace(original, data_accessor=BadOkReader()), disk)
    assert type(result) is Err
    assert "expected Ok(None)" in result.value.msg

    class DeclineReader(Trace):
        def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
            return Ok(NotImplemented)

    assert rank_save(0, replace(original, data_accessor=DeclineReader()), disk) == Ok(
        None
    )


def test_real_torch_save_zip64_records_and_corrupt_tails(tmp_path):
    import io
    import struct
    import torch
    from gdcp.adapters import dcp

    records = []
    for n in (1, 8, 63, 4096, 65537):
        buffer = io.BytesIO()
        torch.save(torch.arange(n, dtype=torch.int32), buffer)
        records.append(buffer.getvalue())
    path = tmp_path / "mixed.distcp"
    path.write_bytes(b"prefix" + b"".join(records))
    with path.open("rb") as stream:
        start = 6
        for record in records:
            oracle = dcp._payload_record(dcp._Window(stream, start, len(record)))
            assert (
                dcp._fast_payload_record(stream.fileno(), start, len(record)) == oracle
            )
            start += len(record)

    record = records[1]
    end64 = record.index(b"PK\x06\x06")
    loc = end64 + 56
    end = loc + 20
    assert record[loc : loc + 4] == b"PK\x06\x07" and end + 22 == len(record)
    payload, size = dcp._payload_record(io.BytesIO(record))
    for offset, replacement in [
        (end64, b"BAD!"),
        (end64 + 4, struct.pack("<Q", 45)),
        (end64 + 24, struct.pack("<Q", 99)),
        (loc, b"BAD!"),
        (loc + 8, struct.pack("<Q", end64 + 1)),
        (loc + 16, struct.pack("<I", 2)),
        (end + 10, b"\xff\xff"),
        (end + 16, b"\xff" * 4),
        (payload + size + 4, b"BAD!"),
    ]:
        bad = bytearray(record)
        bad[offset : offset + len(replacement)] = replacement
        path.write_bytes(bad)
        with path.open("rb") as stream:
            assert dcp._fast_payload_record(stream.fileno(), 0, len(bad)) is None


@pytest.mark.parametrize("invalid", ["signature", "next_member", "next_archive"])
def test_dcp_rejects_invalid_local_payload(tmp_path, invalid):
    pytest.importorskip("torch")
    from gdcp.adapters import dcp

    record = bytearray(
        _write_zip_record([("a/data/0", b"1234"), ("a/other", b"x" * 120)])
    )
    if invalid == "signature":
        record[:4] = b"BAD!"
    else:
        record[28:30] = (40 if invalid == "next_member" else len(record)).to_bytes(
            2, "little"
        )
    path = tmp_path / "records.distcp"
    path.write_bytes(record * 2)
    with path.open("rb") as stream:
        assert dcp._fast_payload_record(stream.fileno(), 0, len(record)) is None
        with pytest.raises(ValueError, match="local|payload"):
            dcp._payload_record(dcp._Window(stream, 0, len(record)))


def test_dcp_preflight_reuses_zip_tail(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from gdcp.adapters import dcp

    path = tmp_path / "small.distcp"
    torch.save(torch.zeros(8), path)
    size = path.stat().st_size
    reads = []
    pread = dcp.os.pread

    def read(fd, count, offset):
        reads.append((count, offset))
        return pread(fd, count, offset)

    monkeypatch.setattr(dcp.os, "pread", read)
    with path.open("rb") as handle:
        expected = dcp._payload_record(dcp._Window(handle, 0, size))
        reads.clear()
        assert dcp._fast_payload_record(handle.fileno(), 0, size) == expected
    assert reads == [(size, 0)]
