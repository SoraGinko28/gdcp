"""Bounded resident CPU scratch buffers and deterministic block patterns."""

from __future__ import annotations

import ctypes
import hashlib
import math
import mmap
from time import perf_counter_ns
from typing import Iterator

import torch


class MetaLoadSink:
    """Resident Meta CPU-target buffer prepared before the phase timer starts.

    Faithful mode assigns every local tensor a disjoint byte interval. Ring mode
    reuses one bounded anonymous mapping while keeping each callback contiguous.
    """

    DEFAULT_RING_BYTES = 256 * 1024**2

    def __init__(
        self,
        tensor_bytes: dict[str, int],
        mode: str = "faithful",
        capacity: int | None = None,
    ) -> None:
        if mode not in ("faithful", "ring"):
            raise ValueError(f"Unknown resident Meta load sink mode: {mode}")
        if any(not isinstance(size, int) or size < 0 for size in tensor_bytes.values()):
            raise ValueError("Meta load sink tensor sizes must be nonnegative integers")
        if capacity is not None and (not isinstance(capacity, int) or capacity < 8):
            raise ValueError("Meta load sink capacity must be at least 8 bytes")
        if mode == "faithful" and capacity is not None:
            raise ValueError("Meta load sink capacity requires ring mode")
        self.mode = mode
        self.tensor_bytes = dict(tensor_bytes)
        self.tensor_offsets: dict[str, int] = {}
        total = 0
        for name, size in self.tensor_bytes.items():
            self.tensor_offsets[name] = total
            total += size
        self.local_shard_bytes = total
        self.capacity = (
            total
            if mode == "faithful"
            else min(total, self.DEFAULT_RING_BYTES if capacity is None else capacity)
        )
        self.buffer: mmap.mmap | None = None
        self.address = 0
        self.cursor = 0
        started = perf_counter_ns()
        if self.capacity:
            self.buffer = mmap.mmap(
                -1, self.capacity, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            )
            self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
            ctypes.memset(self.address, 0, self.capacity)
        self.prepared_ns = perf_counter_ns()
        self.prepare_duration_ns = self.prepared_ns - started

    def report(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "local_shard_bytes": self.local_shard_bytes,
            "resident_buffer_bytes": self.capacity,
            "prepared_ns": self.prepared_ns,
            "prepare_duration_ns": self.prepare_duration_ns,
            "prefaulted": True,
            "preparation_inside_load_call": False,
        }

    def pieces(
        self, name: str, local_offset: int, size: int, itemsize: int
    ) -> Iterator[tuple[int, int, int]]:
        """Yield (range-relative offset, mapping offset, length) without IO."""
        if name not in self.tensor_bytes or not (
            0 <= local_offset <= local_offset + size <= self.tensor_bytes[name]
        ):
            raise ValueError(
                f"Meta load sink range lies outside prepared tensor: {name}"
            )
        if not size:
            return
        if self.mode == "faithful":
            yield 0, self.tensor_offsets[name] + local_offset, size
            return
        capacity = self.capacity // itemsize * itemsize
        if capacity < itemsize:
            raise ValueError("Meta load sink ring cannot hold one tensor element")
        relative = 0
        while relative < size:
            self.cursor = (self.cursor + itemsize - 1) // itemsize * itemsize
            length = min(size - relative, capacity)
            if self.cursor + length > capacity:
                self.cursor = 0
            offset = self.cursor
            self.cursor += length
            yield relative, offset, length
            relative += length


class MetaSaveSource(MetaLoadSink):
    """Write-faulted CPU-target source: disjoint faithful pages or one ring."""

    def report(self) -> dict[str, object]:
        report = super().report()
        report.pop("preparation_inside_load_call", None)
        report["preparation_inside_save_call"] = False
        return report


def pattern_blocks(
    shape: tuple[int, ...],
    offsets: tuple[int, ...],
    global_shape: tuple[int, ...],
    name: str,
    dtype: torch.dtype,
    block: int = 262144,
    mode: str = "position",
) -> Iterator[tuple[int, torch.Tensor]]:
    """Deterministic position/arange values indexed by global row-major flat offset."""
    if mode not in ("position", "arange"):
        raise ValueError(f"Unknown data pattern: {mode}")
    salt = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    shape_t = tuple(shape)
    offsets_t = tuple(offsets)
    global_t = tuple(global_shape)

    def values(flat_index: torch.Tensor) -> torch.Tensor:
        if mode == "arange":
            modulus = 2048
            if dtype == torch.bool:
                modulus = 2
            elif not dtype.is_floating_point and not dtype.is_complex:
                modulus = min(modulus, torch.iinfo(dtype).max + 1)
            return (flat_index % modulus).to(dtype)
        x = ((flat_index ^ salt) * 1103515245 + 12345) & 0x7FFFFFFF
        x = (x ^ (x >> 11)) % 251 + 1
        if dtype == torch.bool:
            x = x % 2
        elif dtype == torch.int8:
            x = x % 127
        return x.to(dtype)

    if len(shape_t) == 0:
        yield 0, values(torch.zeros(1, dtype=torch.int64))
        return
    if math.prod(shape_t) == 0:
        return
    strides = [math.prod(global_t[i + 1 :]) for i in range(len(global_t))]
    inner = torch.zeros((), dtype=torch.int64)
    for dim in range(1, len(shape_t)):
        axis = (
            offsets_t[dim] + torch.arange(shape_t[dim], dtype=torch.int64)
        ) * strides[dim]
        inner = inner.reshape(*inner.shape, 1) + axis
    inner = inner.reshape(-1)
    rows_per_slab = max(1, block // inner.numel())
    for r0 in range(0, shape_t[0], rows_per_slab):
        r1 = min(shape_t[0], r0 + rows_per_slab)
        rows = (offsets_t[0] + torch.arange(r0, r1, dtype=torch.int64)) * strides[0]
        yield r0 * inner.numel(), values((rows[:, None] + inner[None, :]).reshape(-1))
