"""Hash owned bytes through the same public accessor used for checkpoint I/O."""

import ctypes
from hashlib import sha256
from types import SimpleNamespace

from gdtensor.access import _strided_method
from gdtensor.builder import CheckFailedError, Err, Ok


_DIGEST_CHUNK = 64 * 1024 * 1024


def _read_chunk(accessor, key, cursor, size, digest):
    seen = 0

    def consume(pointer, delivered):
        nonlocal seen
        if delivered < 0 or seen + delivered > size:
            msg = f"{key}: accessor delivered {seen + delivered} bytes for {size}-byte read"
            return Err(CheckFailedError("replica_digest", msg))
        digest.update((ctypes.c_ubyte * delivered).from_address(pointer))
        seen += delivered
        return Ok(None)

    request = SimpleNamespace(
        global_tensor_id=key, global_tensor_offset=cursor, size=size
    )
    result = accessor.read_to_buffer(request, consume)
    _require_result(key, result)
    if seen != size:
        raise ValueError(f"{key}: accessor delivered {seen} bytes for {size}-byte read")


def _require_result(key, result):
    if type(result) is Err:
        raise ValueError(f"{key}: {result.value.msg}")
    if type(result) is not Ok:
        raise ValueError(f"{key}: accessor returned {result!r}, not a Result")
    if result.value is not None:
        raise ValueError(f"{key}: accessor returned {result!r}, expected Ok(None)")


def _hash_interval(accessor, key, start, end, chunk, digest):
    cursor = start
    while cursor < end:
        size = min(chunk, end - cursor)
        _read_chunk(accessor, key, cursor, size, digest)
        cursor += size


def _hash_intervals(accessor, key, intervals, chunk, digest):
    for a, b in intervals:
        _hash_interval(accessor, key, a, b, chunk, digest)


def _digest_rows(accessor, key, intervals, chunk, digest):
    # Replica verification visits the same packed rows as save. Hash regular
    # stripes in bounded batches in precisely the original byte order.
    read = _strided_method(accessor, "_read_strided_to_buffer", "read_to_buffer")
    if read is None or len(intervals) < 2:
        return False
    start, end = intervals[0]
    width, step = end - start, intervals[1][0] - start
    if not 0 < width <= chunk or not all(
        a == start + i * step and b - a == width for i, (a, b) in enumerate(intervals)
    ):
        return False
    rows = max(1, min(chunk, 4 << 20) // width)
    for i in range(0, len(intervals), rows):
        count = min(rows, len(intervals) - i)
        buffer = memoryview(bytearray(count * width))
        result = read(key, start + i * step, width, (count,), (step,), buffer)
        if result is NotImplemented or (
            type(result) is Ok and result.value is NotImplemented
        ):
            _hash_intervals(accessor, key, intervals[i : i + count], chunk, digest)
        else:
            _require_result(key, result)
            digest.update(buffer)
    return True


def owned_digest(component, key):
    digest = sha256()
    accessor = component.source_accessor or component.accessor
    assert component.data_request is not None
    chunk = max(1, _DIGEST_CHUNK)
    intervals = component.data_request.ownership[key]
    if not _digest_rows(accessor, key, intervals, chunk, digest):
        _hash_intervals(accessor, key, intervals, chunk, digest)
    # Checks must not leave the default accessor's consecutive-range staging
    # session open before the executor begins reading the component again.
    if component.source_accessor is not None:
        component.source_accessor.finish()
    return digest.digest()
