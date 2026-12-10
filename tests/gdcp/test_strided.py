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
