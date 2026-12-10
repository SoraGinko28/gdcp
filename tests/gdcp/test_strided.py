"""GDCP v1 strided ownership and packed torch byte access regression tests."""

import os
from types import SimpleNamespace

import pytest

from tests.support.gdcp_launch import NCCL_BACKENDS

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
    from gdtensor_conn._geometry import participants_of

    tables = [balanced_save_view(_writer_model(), 8).d_tensor_table for _ in range(8)]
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
    from gdcp.policy import PerRankPolicy
    from tests.support.setup_plans import Trace, storage_view

    original = _writer_model()
    table, layout = PerRankPolicy().plan(
        SimpleNamespace(table=original.d_tensor_table), 8
    )
    disk = storage_view(table, layout, Trace())
    rotated = _rank_transfer_counts(original, disk)
    balanced = _rank_transfer_counts(balanced_save_view(original, 8), disk)
    assert sum(rotated) == sum(balanced)
    assert max(rotated) / min(rotated) > 3
    assert max(balanced) / min(balanced) <= 1.1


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
