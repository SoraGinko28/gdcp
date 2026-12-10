"""Hash owned bytes through the same public accessor used for checkpoint I/O."""

import ctypes
from hashlib import sha256
from types import SimpleNamespace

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
    if type(result) is Err:
        raise ValueError(f"{key}: {result.value.msg}")
    if seen != size:
        raise ValueError(f"{key}: accessor delivered {seen} bytes for {size}-byte read")


def _hash_interval(accessor, key, start, end, chunk, digest):
    cursor = start
    while cursor < end:
        size = min(chunk, end - cursor)
        _read_chunk(accessor, key, cursor, size, digest)
        cursor += size


def owned_digest(component, key):
    digest = sha256()
    accessor = component.source_accessor or component.accessor
    assert component.data_request is not None
    ownership = component.data_request.ownership[key]
    packed = getattr(component.source_accessor, "packed_digest", None)
    nbytes = sum(end - start for start, end in ownership)
    if packed is not None and nbytes and packed(key, digest, nbytes):
        return digest.digest()
    chunk = max(1, _DIGEST_CHUNK)
    for start, end in ownership:
        _hash_interval(accessor, key, start, end, chunk, digest)
    # Checks must not leave the default accessor's consecutive-range staging
    # session open before the executor begins reading the component again.
    if component.source_accessor is not None:
        component.source_accessor.finish()
    return digest.digest()
