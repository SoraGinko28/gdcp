"""Hash owned bytes through the same public accessor used for checkpoint I/O."""

import ctypes
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from types import SimpleNamespace

from gdtensor.builder import CheckFailedError, Err, Ok


_DIGEST_CHUNK = 64 * 1024 * 1024
_HASH_WORKERS = min(4, max(1, os.cpu_count() or 1))
_MAX_PENDING_HASH_BYTES = 64 << 20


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


def _ownership_nbytes(ownership, key):
    nbytes_fn = getattr(ownership, "nbytes", None)
    if nbytes_fn is not None:
        return nbytes_fn(key)
    return sum(end - start for start, end in ownership[key])


def owned_digest(component, key):
    digest = sha256()
    accessor = component.source_accessor or component.accessor
    assert component.data_request is not None
    packed = getattr(component.source_accessor, "packed_digest", None)
    nbytes = _ownership_nbytes(component.data_request.ownership, key)
    if packed is not None and nbytes and packed(key, digest, nbytes):
        return digest.digest()
    ownership = component.data_request.ownership[key]
    chunk = max(1, _DIGEST_CHUNK)
    for start, end in ownership:
        _hash_interval(accessor, key, start, end, chunk, digest)
    # Checks must not leave the default accessor's consecutive-range staging
    # session open before the executor begins reading the component again.
    if component.source_accessor is not None:
        component.source_accessor.finish()
    return digest.digest()


def _fast_packed_bytes(component, key, nbytes):
    source = getattr(component, "source_accessor", None)
    accessor = source or getattr(component, "accessor", None)
    if source is None or source is not accessor or nbytes <= 0:
        return None
    getter = getattr(source, "packed_bytes", None)
    return None if getter is None else getter(key, nbytes)


def _sha256_view(view):
    return sha256(view).digest()


def _flush_pending(pending, out, pending_bytes, limit_count, limit_bytes):
    while pending and (len(pending) >= limit_count or pending_bytes >= limit_bytes):
        owner_key, size, fut = pending.popleft()
        out[owner_key] = fut.result()
        pending_bytes -= size
    return pending_bytes


def _queue_digest(pool, pending, out, owner_key, component, key, nbytes):
    view = _fast_packed_bytes(component, key, nbytes)
    if view is None:
        out[owner_key] = owned_digest(component, key)
        return 0
    pending.append((owner_key, len(view), pool.submit(_sha256_view, view)))
    return len(view)


def owned_digests_batched(items):
    """Compute ``owned_digest`` per item, pipelining CPU SHA-256 over ThreadPool."""
    out = {}
    pending = deque()
    pending_bytes = 0
    max_inflight = _HASH_WORKERS * 2
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS) as pool:
        for owner_key, component, key, nbytes in items:
            pending_bytes += _queue_digest(
                pool, pending, out, owner_key, component, key, nbytes
            )
            pending_bytes = _flush_pending(
                pending,
                out,
                pending_bytes,
                max_inflight,
                _MAX_PENDING_HASH_BYTES,
            )
        _flush_pending(pending, out, pending_bytes, 1, 0)
    return out
