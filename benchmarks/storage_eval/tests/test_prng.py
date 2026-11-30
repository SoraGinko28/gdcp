"""Byte oracle, incompressibility, bounded accessor and timing regressions."""

import ctypes
import time
import zlib
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
import torch
from gdcp import DataAccessorRequest
from gdtensor.builder import Ok
from gdtensor.internal.ranges import RangeFromComputeView as global_range

from benchmarks.storage_eval.accessor import MetaAccessor
from benchmarks.storage_eval.patterns import (
    POOL_WORDS,
    _pool,
    _salt,
    benchmark_prng,
    fill_prng,
    splitmix64,
)
from benchmarks.storage_eval.stages import stage_buckets


def _request(tensors, *, mode: Literal["save", "load"] = "save", ownership=None):
    ownership = ownership or {
        key: ((0, tensor.numel() * tensor.element_size()),)
        for key, tensor in tensors.items()
    }

    def local_offset(key, offset, size):
        packed = 0
        for start, end in ownership[key]:
            if start <= offset <= offset + size <= end:
                return packed + offset - start
            packed += end - start
        raise ValueError("range is outside owned bytes")

    return DataAccessorRequest("model", mode, tensors, ownership, local_offset)


def test_prng_slice_and_word_oracle():
    key = "state.example.exp_avg"
    full = bytearray(9 << 20)
    fill_prng(full, key)
    for start, end in [
        (1, 4),
        (7, 16),
        (4091, 4108),
        (8192, 9723),
        (8 << 20, len(full)),
    ]:
        part = np.empty(end - start, dtype=np.uint8)
        fill_prng(part, key, start)
        assert part.tobytes() == full[start:end]

    salt = _salt(key)
    boundary = (-salt) % POOL_WORDS
    for index in (0, 511, 512, max(0, boundary - 1), boundary, (1 << 37) + 591):
        expected = int(_pool()[(index + salt) % POOL_WORDS]) ^ splitmix64(
            salt ^ (index >> 9)
        )
        output = bytearray(8)
        fill_prng(output, key, index * 8)
        assert int.from_bytes(output, "little") == expected
    different = bytearray(4096)
    fill_prng(different, key + ".different")
    assert different != full[:4096]


def test_prng_compression_block_dedup_and_benchmark():
    payload = bytearray(20 << 20)
    fill_prng(payload, "weight")
    assert len(zlib.compress(payload)) / len(payload) > 0.99
    assert len(
        {bytes(payload[i : i + 4096]) for i in range(0, len(payload), 4096)}
    ) == (len(payload) // 4096)
    assert benchmark_prng(total_bytes=8 << 20, chunk_bytes=1 << 20) > 0.1


def test_accessor_prng_timing_and_observed_scalar():
    req = _request(
        {"weight": torch.empty(17, device="meta"), "counter": torch.tensor(321)}
    )
    source = MetaAccessor(req, pattern="prng", block_bytes=128)
    sink = None
    packed = bytearray()

    def consume(ptr, size):
        time.sleep(0.05)
        packed.extend(ctypes.string_at(ptr, size))
        return Ok(None)

    try:
        started = time.perf_counter()
        assert isinstance(
            source.read_to_buffer(global_range("weight", 0, 68), consume), Ok
        )
        assert isinstance(
            source.read_to_buffer(global_range("counter", 0, 8), consume), Ok
        )
        elapsed = time.perf_counter() - started
        details = source.report()
        assert 0 < details["accessor_gen_seconds"] < elapsed - 0.07
        assert details["observed_scalars"] == {
            "counter": {"dtype": "torch.int64", "shape": [], "hex": packed[68:].hex()}
        }
        load = replace(
            req,
            mode="load",
            tensors={"weight": req.tensors["weight"], "counter": torch.tensor(0)},
        )
        sink = MetaAccessor(
            load,
            pattern="prng",
            sink="check",
            scalar_values=details["observed_scalars"],
        )

        def write(raw):
            def callback(ptr, size):
                time.sleep(0.05)
                ctypes.memmove(ptr, bytes(raw), size)
                return Ok(None)

            return callback

        started = time.perf_counter()
        assert isinstance(
            sink.write_from_buffer(global_range("weight", 0, 68), write(packed[:68])),
            Ok,
        )
        assert isinstance(
            sink.write_from_buffer(global_range("counter", 0, 8), write(packed[68:])),
            Ok,
        )
        assert (
            0
            < sink.report()["accessor_check_seconds"]
            < time.perf_counter() - started - 0.07
        )
        assert sink.verified_bytes == 76
        assert load.tensors["counter"].item() == 321
    finally:
        source.close()
        if sink is not None:
            sink.close()


def test_stage_buckets_use_exclusive_wall_and_subtract_accessor():
    times = {
        name: {"seconds": seconds}
        for name, seconds in {
            "mapping": 1,
            "tensor-schema": 1,
            "inventory": 1,
            "manifest": 1,
            "payload-io": 4,
            "rank-agreement-digests": 1,
            "publish-finish": 1,
        }.items()
    }
    buckets = stage_buckets(12, times, 1, 0.5)
    assert buckets == {
        "cpu-plan": 2,
        "collective": 1,
        "metadata-io": 2,
        "payload-io": 2.5,
        "accessor": 1.5,
        "commit": 1,
        "unattributed": 2,
    }
    assert sum(buckets.values()) == pytest.approx(12)
    assert stage_buckets(1, {}, 0.25)["payload-io"] == 0
