"""Bounded pattern sources and sinks for GDCP's public accessor extension.

GDCP supplies ownership and packed-local offset translation; this module never
reconstructs DTensor geometry. Pattern generation follows ``sharding.pattern_blocks``
by global flat element, including ranges that begin or end inside an element.
Only the source/check block and resident rings are bounded here. GDTensor still
stages complete copy ranges, unchanged from its normal executor.
"""

from __future__ import annotations

import ctypes
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch
from gdtensor.access import DTensorDataAccessor
from gdtensor.builder import Err, InvalidArgumentError, Ok
from torch.distributed.tensor import DTensor

from benchmarks.storage_eval.patterns import fill_prng
from benchmarks.storage_eval.meta_io import MetaLoadSink, MetaSaveSource
from benchmarks.storage_eval.meta_io import pattern_blocks

if TYPE_CHECKING:
    from gdcp import DataAccessorRequest


_memcmp = ctypes.CDLL(None).memcmp
_memcmp.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
_memcmp.restype = ctypes.c_int


def _local_tensor(tensor):
    return (
        tensor.to_local().detach() if isinstance(tensor, DTensor) else tensor.detach()
    )


def _bytes(tensor):
    return tensor.reshape(-1).view(torch.uint8)


def scalar_record(tensor):
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "hex": _bytes(tensor.contiguous()).numpy().tobytes().hex(),
    }


class MetaAccessor(DTensorDataAccessor):
    """Generate meta bytes on save; receive them into a ring or checking sink.

    ``request`` is GDCP's public ``DataAccessorRequest``. ``pattern`` is ``zero``,
    ``position`` or ``arange``; the checkpoint key is the exact pattern name.
    CPU tensors, including optimizer ``step`` scalars, retain their actual bytes.
    For a check sink, ``scalar_values`` can supply expected CPU scalar tensors,
    keyed exactly as in ``request.tensors``. All supplied bytes are compared;
    unsupplied CPU scalars are restored normally and counted separately.

    A factory can retain instances and use ``report()`` after the operation.
    ``finish()`` retains the bounded rings for another executor phase; ``close()``
    releases them. The maximum requested range records the executor staging bound,
    independently of the smaller pattern and ring capacities.
    """

    def __init__(
        self,
        request: DataAccessorRequest,
        pattern="position",
        sink="ring",
        block_bytes=8 << 20,
        ring_bytes=8 << 20,
        scalar_values: Mapping[str, torch.Tensor | dict] | None = None,
    ):
        if pattern not in ("zero", "position", "arange", "prng"):
            raise ValueError(f"Unknown GDCP pattern: {pattern}")
        if sink not in ("ring", "check"):
            raise ValueError(f"Unknown GDCP sink: {sink}")
        for name, size in (("block_bytes", block_bytes), ("ring_bytes", ring_bytes)):
            if not isinstance(size, int) or size < 8:
                raise ValueError(f"{name} must be at least 8 bytes")
        self.request = request
        self.pattern, self.sink = pattern, sink
        self.block_bytes, self.ring_bytes = block_bytes, ring_bytes
        self.scalar_values = scalar_values if scalar_values is not None else {}
        self.observed_scalars = {}
        self.accessor_gen_seconds = self.accessor_check_seconds = 0.0
        self._scratch = None
        self.tensor_bytes = {
            key: sum(end - start for start, end in request.ownership[key])
            for key in request.tensors
        }
        self.meta_bytes = {
            key: self.tensor_bytes[key]
            for key, tensor in request.tensors.items()
            if _local_tensor(tensor).is_meta
        }
        self.maximum_range_bytes = 0
        self.maximum_range_tensor = None
        self.generated_bytes = self.loaded_bytes = self.verified_bytes = 0
        self.pattern_verified_bytes = self.scalar_verified_bytes = self.scalar_bytes = 0
        self._source: MetaSaveSource | None = None
        self._sink: MetaLoadSink | None = None
        if request.mode == "save":
            self._prepare_source()
        else:
            self._prepare_sink()

    def _prepare_source(self):
        if self._source is None:
            self._source = MetaSaveSource(
                self.meta_bytes,
                mode="ring",
                capacity=min(self.block_bytes, self.ring_bytes),
            )
        return self._source

    def _prepare_sink(self):
        if self._sink is None:
            capacity = (
                min(self.ring_bytes, self.block_bytes)
                if self.sink == "check"
                else self.ring_bytes
            )
            self._sink = MetaLoadSink(self.meta_bytes, mode="ring", capacity=capacity)
        return self._sink

    def _range(self, rng):
        key, start, size = rng.global_tensor_id, rng.global_tensor_offset, rng.size
        if size < 0 or start < 0:
            raise ValueError(f"{key}: negative byte range")
        tensor = self.request.tensors[key]
        local_offset = self.request.local_offset(key, start, size)
        if local_offset < 0 or local_offset + size > self.tensor_bytes[key]:
            raise ValueError(f"{key}: byte range lies outside the packed local tensor")
        if size > self.maximum_range_bytes:
            self.maximum_range_bytes, self.maximum_range_tensor = size, key
        return key, tensor, local_offset, size

    def _expected_bytes(self, key, tensor, global_start, length):
        if self.pattern == "zero":
            return torch.zeros(length, dtype=torch.uint8)
        width = tensor.element_size()
        first, leading = divmod(global_start, width)
        count = (leading + length + width - 1) // width
        if not count:
            return torch.empty(0, dtype=torch.uint8)
        # Flattening the requested interval avoids constructing a full tensor or
        # a complete row for column, strided, or very wide tensor geometries.
        values = next(
            pattern_blocks(
                (count,),
                (first,),
                (tensor.numel(),),
                key,
                tensor.dtype,
                block=count,
                mode=self.pattern,
            )
        )[1]
        return _bytes(values)[leading : leading + length]

    @staticmethod
    def _callback(callback, pointer, size):
        result = callback(pointer, size)
        if type(result) not in (Ok, Err):
            raise ValueError("buffer callback must return a GDTensor Result")
        return result

    def _cpu(self, rng, callback, write):
        key, tensor, offset, size = self._range(rng)
        local = _local_tensor(tensor)
        if local.device.type != "cpu":
            raise ValueError(f"{key}: MetaAccessor requires meta or CPU tensors")
        host = local if local.is_contiguous() else local.contiguous()
        data = _bytes(host)[offset : offset + size]
        result = self._callback(callback, data.data_ptr(), size)
        if type(result) is Err:
            return result
        if write:
            if self.sink == "check" and key in self.scalar_values:
                expected = self.scalar_values[key]
                if isinstance(expected, torch.Tensor):
                    expected = scalar_record(expected.detach().cpu())
                if expected["shape"] != list(local.shape) or expected["dtype"] != str(
                    local.dtype
                ):
                    raise ValueError(f"{key}: expected CPU scalar metadata differs")
                expected_hex = expected["hex"]
                if not isinstance(expected_hex, str) or (
                    data.numpy().tobytes()
                    != bytes.fromhex(expected_hex)[offset : offset + size]
                ):
                    raise ValueError(
                        f"{key}: CPU scalar byte mismatch at local byte {offset}"
                    )
                self.scalar_verified_bytes += size
                self.verified_bytes += size
            if host is not local:
                with torch.no_grad():
                    local.copy_(host)
            self.loaded_bytes += size
        else:
            if local.ndim == 0:
                self.observed_scalars[key] = scalar_record(host)
            self.generated_bytes += size
        self.scalar_bytes += size
        return result

    def _timed_transfer(self, transfer, global_range, callback, timer):
        callback_seconds = 0.0

        def timed_callback(pointer, length):
            nonlocal callback_seconds
            started = time.perf_counter()
            try:
                return callback(pointer, length)
            finally:
                callback_seconds += time.perf_counter() - started

        started = time.perf_counter()
        try:
            return transfer(global_range, timed_callback)
        finally:
            elapsed = time.perf_counter() - started - callback_seconds
            setattr(self, timer, getattr(self, timer) + max(0.0, elapsed))

    def read_to_buffer(self, global_range, read_to_buffer):
        return self._timed_transfer(
            self._read_to_buffer, global_range, read_to_buffer, "accessor_gen_seconds"
        )

    def _read_to_buffer(self, global_range, read_to_buffer):
        try:
            key, tensor, offset, size = self._range(global_range)
            if not _local_tensor(tensor).is_meta:
                return self._cpu(global_range, read_to_buffer, False)
            if not size:
                return self._callback(read_to_buffer, 0, 0)
            source = self._prepare_source()
            for relative, ring_offset, length in source.pieces(key, offset, size, 1):
                address = source.address + ring_offset
                global_start = global_range.global_tensor_offset + relative
                if self.pattern == "prng":
                    assert source.buffer is not None
                    with memoryview(source.buffer) as view:
                        fill_prng(
                            view[ring_offset : ring_offset + length], key, global_start
                        )
                elif self.pattern == "zero":
                    ctypes.memset(address, 0, length)
                else:
                    expected = self._expected_bytes(key, tensor, global_start, length)
                    ctypes.memmove(address, expected.data_ptr(), length)
                result = self._callback(read_to_buffer, address, length)
                if type(result) is Err:
                    return result
                self.generated_bytes += length
            return Ok(None)
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))

    def write_from_buffer(self, global_range, write_from_buffer):
        return self._timed_transfer(
            self._write_from_buffer,
            global_range,
            write_from_buffer,
            "accessor_check_seconds",
        )

    def _write_from_buffer(self, global_range, write_from_buffer):
        try:
            key, tensor, offset, size = self._range(global_range)
            if not _local_tensor(tensor).is_meta:
                return self._cpu(global_range, write_from_buffer, True)
            if not size:
                return self._callback(write_from_buffer, 0, 0)
            sink = self._prepare_sink()
            for relative, ring_offset, length in sink.pieces(key, offset, size, 1):
                result = self._callback(
                    write_from_buffer, sink.address + ring_offset, length
                )
                if type(result) is Err:
                    return result
                self.loaded_bytes += length
                if self.sink == "check":
                    global_start = global_range.global_tensor_offset + relative
                    if self.pattern == "prng":
                        self._check_prng(sink, ring_offset, length, key, global_start)
                    else:
                        actual = torch.frombuffer(
                            sink.buffer,
                            dtype=torch.uint8,
                            count=length,
                            offset=ring_offset,
                        )
                        expected = self._expected_bytes(
                            key, tensor, global_start, length
                        )
                        if not torch.equal(actual, expected):
                            first = int(torch.ne(actual, expected).nonzero()[0].item())
                            byte = global_start + first
                            raise ValueError(
                                f"{key}: pattern byte mismatch at global byte {byte}"
                            )
                    self.pattern_verified_bytes += length
                    self.verified_bytes += length
            return Ok(None)
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))

    def _check_prng(self, sink, offset, length, key, global_start):
        if self._scratch is None:
            self._scratch = np.empty(sink.capacity, dtype=np.uint8)
        expected = self._scratch[:length]
        fill_prng(expected, key, global_start)
        if _memcmp(sink.address + offset, expected.ctypes.data, length):
            actual = np.frombuffer(
                sink.buffer, dtype=np.uint8, count=length, offset=offset
            )
            first = next(
                i
                for i, (a, b) in enumerate(zip(actual, expected, strict=True))
                if a != b
            )
            raise ValueError(
                f"{key}: pattern byte mismatch at global byte {global_start + first}"
            )

    def finish(self):
        """Keep the bounded rings usable across synchronous executor phases."""

    def close(self):
        """Release this accessor's resident ring mappings."""
        self._scratch = None
        for name in ("_source", "_sink"):
            ring = getattr(self, name)
            if ring is not None and ring.buffer is not None:
                ring.buffer.close()
                ring.buffer = None
                ring.address = 0
            setattr(self, name, None)

    def report(self):
        largest_key = max(
            self.tensor_bytes, key=lambda key: self.tensor_bytes[key], default=None
        )
        return dict(
            component=self.request.component,
            mode=self.request.mode,
            pattern=self.pattern,
            sink=self.sink,
            maximum_range_bytes=self.maximum_range_bytes,
            maximum_range_tensor=self.maximum_range_tensor,
            largest_local_tensor=largest_key,
            largest_local_tensor_bytes=(
                self.tensor_bytes.get(largest_key, 0) if largest_key is not None else 0
            ),
            generated_bytes=self.generated_bytes,
            loaded_bytes=self.loaded_bytes,
            verified_bytes=self.verified_bytes,
            pattern_verified_bytes=self.pattern_verified_bytes,
            scalar_verified_bytes=self.scalar_verified_bytes,
            scalar_bytes=self.scalar_bytes,
            source_ring_bytes=0 if self._source is None else self._source.capacity,
            sink_ring_bytes=0 if self._sink is None else self._sink.capacity,
            block_bytes=self.block_bytes,
            accessor_gen_seconds=self.accessor_gen_seconds,
            accessor_check_seconds=self.accessor_check_seconds,
            observed_scalars=self.observed_scalars,
        )
