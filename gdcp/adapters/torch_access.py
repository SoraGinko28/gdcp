"""Access live local torch tensors as raw bytes, including BF16 and scalars."""

from bisect import bisect_right
from functools import wraps
from hashlib import sha256
from itertools import accumulate
from math import prod
import sys
from tempfile import TemporaryFile

import numpy as np
import torch
from torch.distributed.tensor import DTensor

from gdtensor.access import DTensorDataAccessor, _bind_strided_to
from gdtensor.builder import Err, InvalidArgumentError, Ok

from .access_checks import DigestQueue


def _local_tensor(tensor):
    return (
        tensor.to_local().detach() if isinstance(tensor, DTensor) else tensor.detach()
    )


def _compute_spans(shape, lo, hi, width):
    spans = []
    for dim, (length, start, end) in enumerate(zip(shape, lo, hi, strict=True)):
        if end - start != length:
            stride = prod(shape[dim + 1 :]) * width
            spans.append((length * stride, start * stride, (end - start) * stride))
    return tuple(spans)


def _shard_spans(tensor, box, templates):
    """Share stripes only after validating each live tensor's local shape."""
    if box is None:
        return ()
    if len(box) == 3:
        shape, lo, hi = box
        local = _local_tensor(tensor)
        width = local.element_size()
        key = id(box), width, local.numel()
        if key not in templates:
            if (
                prod(end - start for start, end in zip(lo, hi, strict=True))
                != local.numel()
            ):
                raise ValueError("planned shard shape differs from the local tensor")
            templates[key] = _compute_spans(shape, lo, hi, width)
    else:
        if tensor.ndim == 0:
            return ()
        lo, hi = box
        local_shape = tuple(tensor.to_local().shape)
        width = tensor.element_size()
        key = id(box), width, tuple(tensor.shape), local_shape
        if key not in templates:
            if (
                tuple(end - start for start, end in zip(lo, hi, strict=True))
                != local_shape
            ):
                raise ValueError("planned shard shape differs from the local DTensor")
            templates[key] = _compute_spans(tensor.shape, lo, hi, width)
    return templates[key]


def _local_offset(spans, offset, size):
    for period, start, width in spans:
        block, within = divmod(offset, period)
        relative = within - start
        if relative < 0 or relative + size > width:
            raise ValueError("range is outside the local shard")
        offset = block * width + relative
    return offset


def _finish_write(key, tensor, host, written, slot=None):
    if written != tensor.numel() * tensor.element_size():
        raise ValueError(f"{key}: incomplete local tensor load")
    if slot is not None:
        slot.upload(tensor, host)
    elif host.data_ptr() != tensor.data_ptr():
        with torch.no_grad():
            tensor.copy_(host)


def _byte_runs(owned, width):
    starts = tuple(int(start) * width for start, _ in owned)
    ends = tuple(int(end) * width for _, end in owned)
    prefix = tuple(
        accumulate((end - start for start, end in zip(starts, ends)), initial=0)
    )
    return starts, ends, prefix


def _run_offset(runs, offset, size):
    starts, ends, prefix = runs
    index = bisect_right(starts, offset) - 1
    if index < 0 or offset + size > ends[index]:
        raise ValueError("range is outside the local shard")
    return prefix[index] + offset - starts[index]


def tile_offsets(base, counts, strides):
    """Byte offset of every row of a strided tile, in packed (row-major) order."""
    offsets = np.asarray(base, dtype=np.int64)
    for count, stride in zip(counts, strides):
        steps = np.arange(int(count), dtype=np.int64) * int(stride)
        offsets = offsets[..., None] + steps
    return offsets.reshape(tuple(int(count) for count in counts))


def _vector_run_offsets(runs, offsets, size):
    starts, ends, prefix = runs
    index = np.searchsorted(starts, offsets, side="right") - 1
    if (index < 0).any() or (offsets + size > ends[np.maximum(index, 0)]).any():
        raise ValueError("range is outside the local shard")
    return prefix[index] + offsets - starts[index]


def _vector_span_offsets(spans, offsets, size):
    for period, start, width in spans:
        block, within = np.divmod(offsets, period)
        relative = within - start
        if (relative < 0).any() or (relative + size > width).any():
            raise ValueError("range is outside the local shard")
        offsets = block * width + relative
    return offsets


def affine_strides(local, counts):
    """Per-axis local strides if ``local`` is an affine grid, else ``None``."""
    origin = int(local.flat[0])
    steps = []
    for axis, count in enumerate(counts):
        if count > 1:
            index = [0] * len(counts)
            index[axis] = 1
            steps.append(int(local[tuple(index)]) - origin)
        else:
            steps.append(0)
    if any(step < 0 for step in steps):
        return None
    if not np.array_equal(tile_offsets(origin, counts, steps), local):
        return None
    return origin, tuple(steps)


_MAX_PINNED_STAGING_BYTES = 256 << 20


def _wait_slot(slot):
    try:
        slot.wait()
        return None
    except BaseException as exc:
        return exc


def _drain_pinned(slots):
    retained = []
    first_error = None
    for slot in slots or ():
        err = _wait_slot(slot)
        if err is not None:
            retained.append(slot)
            first_error = first_error or err
    return tuple(retained) or None, first_error


class _PinnedSlot:
    """Keep both DMA endpoints alive until this particular upload completes."""

    def __init__(self):
        self.buffer = None
        self.pending = None
        self.target = None

    def wait(self):
        if self.pending is not None:
            self.pending.synchronize()
            self.pending = self.target = None

    def view(self, tensor, nbytes):
        self.wait()
        if self.buffer is None or self.buffer.numel() < nbytes:
            # Release the old allocation before growing within the slot budget.
            self.buffer = None
            self.buffer = torch.empty(
                nbytes, dtype=torch.uint8, device="cpu", pin_memory=True
            )
        return self.buffer[:nbytes].view(tensor.dtype).view(tensor.shape)

    def upload(self, tensor, host):
        stream = torch.cuda.current_stream(tensor.device)
        event = torch.cuda.Event()
        # If enqueue or record raises after CUDA accepted any work, cleanup
        # still has the stream to fence before releasing either endpoint.
        self.pending, self.target = stream, tensor
        with torch.no_grad():
            tensor.copy_(host, non_blocking=True)
        event.record(stream)
        self.pending = event


def _stage_host(tensor, mode, pinned_view):
    if tensor.device.type == "cpu" and tensor.is_contiguous():
        return tensor
    host = pinned_view(tensor) if tensor.device.type == "cuda" else None
    if mode != "read":
        if host is not None:
            return host
        return torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu")
    if host is not None:
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        host.copy_(src)
        return host
    return tensor.contiguous().cpu()


def _regular_run(runs):
    """Recognize equally spaced byte runs once, independently of tile count."""
    starts, ends, _ = runs
    if len(starts) < 2:
        return None
    period, width = starts[1] - starts[0], ends[0] - starts[0]
    if period <= 0 or not 0 < width <= period:
        return None
    if all(
        start == starts[0] + i * period and end - start == width
        for i, (start, end) in enumerate(zip(starts, ends))
    ):
        return period, width
    return None


def _tile_end(base, width, counts, strides):
    if (
        base < 0
        or width <= 0
        or len(counts) != len(strides)
        or any(n <= 0 for n in counts)
    ):
        raise ValueError("invalid byte tile dimensions")
    span = width
    for n, step in reversed(list(zip(counts, strides))):
        if step < 0 or (n > 1 and step < span):
            raise ValueError("invalid or overlapping byte tile strides")
        span += (n - 1) * step
    return base + span


def _pack_stripes(base, width, counts, strides, spans):
    for period, start, length in spans:
        block, within = divmod(base, period)
        # An affine mapping is valid if no combination of axes carries out
        # of this owned stripe. Otherwise use the existing per-range mapper.
        steps = [divmod(step, period) for step in strides]
        last = within + width + sum((n - 1) * r for n, (_, r) in zip(counts, steps))
        if within < start or last > start + length:
            return None
        base = block * length + within - start
        strides = tuple(q * length + r for q, r in steps)
    return base, strides


def _flat_bytes(host):
    # Staging guarantees contiguous logical elements. Singleton (and empty)
    # axes may still have arbitrary strides. Preserve the storage offset while
    # giving dtype reinterpretation the unit element stride it requires.
    return host.as_strided((host.numel(),), (1,)).view(torch.uint8)


_MAX_SNAPSHOT_BYTES = 256 << 20
_SPILL_CHUNK_BYTES = 4 << 20


def _host_copy(tensor):
    return tensor.to(device="cpu", memory_format=torch.contiguous_format, copy=True)


def _bytes(tensor):
    return memoryview(_flat_bytes(tensor).numpy())


def _hash(view):
    return sha256(view).digest()


def _chunks(tensor, max_elements):
    if tensor.is_contiguous():
        yield from tensor.view(-1).split(max_elements)
    elif tensor.numel() <= max_elements:
        yield tensor
    else:
        rows = max(1, max_elements // (tensor.numel() // tensor.shape[0]))
        for part in tensor.split(rows):
            yield from _chunks(
                part.squeeze(0) if len(part) == 1 else part, max_elements
            )


class ReplicaSnapshots:
    def __init__(self, sizes):
        self.sizes = sizes
        self.queue = DigestQueue(_MAX_SNAPSHOT_BYTES)
        self.digests = self.queue.results
        self.captured = set()
        self.spool = None

    def release(self):
        if self.spool is not None:
            self.spool.close()
            self.spool = None

    def capture(self, key, tensor, *, writer):
        self.release()
        size = self.sizes[key]
        if size != tensor.numel() * tensor.element_size():
            raise ValueError(f"{key}: replica size differs from packed local tensor")
        self.queue.reserve(size)
        if size > _MAX_SNAPSHOT_BYTES:
            self._stream(key, tensor, writer)
            self.captured.add(key)
            return None
        host = _host_copy(tensor)
        self.queue.submit(key, _bytes(host), _hash)
        self.captured.add(key)
        return host

    def capture_missing(self, key, tensor):
        if key not in self.captured:
            self.capture(key, _local_tensor(tensor), writer=False)

    def _stream(self, key, tensor, writer):
        # Unusually large shards still cross the device boundary once. Only a
        # writer needs random access for tiles; retain its bytes on private disk.
        digest = sha256()
        if writer:
            self.spool = TemporaryFile()
        step = max(
            1, min(_SPILL_CHUNK_BYTES, _MAX_SNAPSHOT_BYTES) // tensor.element_size()
        )
        for chunk in _chunks(tensor, step):
            view = _bytes(_host_copy(chunk))
            digest.update(view)
            self._spool_chunk(view)
            del view
        self.digests[key] = digest.digest()

    def _spool_chunk(self, view):
        if self.spool is not None and self.spool.write(view) != len(view):
            raise OSError("short write to replica snapshot")

    def read(self, offset, size):
        assert self.spool is not None
        self.spool.seek(offset)
        host = torch.empty(size, dtype=torch.uint8, device="cpu")
        if self.spool.readinto(_bytes(host)) != size:
            raise OSError("short read from replica snapshot")
        return host

    def close(self):
        try:
            self.release()
        finally:
            self.queue.close()


def _byte_view(flat, base, width, counts, strides):
    if _tile_end(base, width, counts, strides) > flat.numel():
        raise ValueError("tile is outside the local tensor")
    return flat.as_strided(
        (*counts, width), (*strides, 1), flat.storage_offset() + base
    )


def _tile_result(fn):
    @wraps(fn)
    def checked(*args):
        try:
            return fn(*args)
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))

    return checked


def _packed_array(buffer, width, counts, loading):
    array = np.frombuffer(buffer, dtype=np.uint8)
    if array.size != width * prod(counts) or (
        not loading and not array.flags.writeable
    ):
        raise ValueError("invalid packed tile buffer size or access mode")
    return array.reshape((*counts, width))


def _copy_bytes(view, packed, loading):
    if loading:
        # Unlike torch.frombuffer, numpy accepts immutable source buffers.
        if view.device.type == "cpu":
            np.copyto(view.numpy(), packed)
        else:
            view.copy_(torch.from_numpy(packed.copy()))
    else:
        np.copyto(packed, view.cpu().numpy())


class TorchAccessor(DTensorDataAccessor):
    """Stage consecutive tensor ranges, overlapping pinned uploads with the next read."""

    def __init__(self, tensors, boxes, intervals=None):
        self.tensors = tensors
        self.boxes = boxes
        self.intervals = intervals or {}
        spans = {}
        self.spans = {
            key: _shard_spans(value, boxes[key], spans)
            if key in boxes and (isinstance(value, DTensor) or len(boxes[key]) == 3)
            else ()
            for key, value in tensors.items()
        }
        self.runs = {}
        self._regular = {}
        self._vector_runs = {}
        templates = {}
        for key, owned in self.intervals.items():
            tensor = tensors[key]
            width = tensor.element_size()
            signature = id(owned), width
            if signature not in templates:
                runs = _byte_runs(owned, width)
                templates[signature] = runs, _regular_run(runs)
            runs, regular = templates[signature]
            if runs[2][-1] != _local_tensor(tensor).numel() * width:
                raise ValueError(
                    f"{key}: planned runs differ from the local DTensor shape"
                )
            self.runs[key] = runs
            self._regular[key] = regular

        self._key = None
        self._tensor = None
        self._host = None
        self._mode = None
        self._written = 0
        self._finished = set()
        self.replica_snapshots: ReplicaSnapshots | None = None
        self._pinned: tuple[_PinnedSlot, _PinnedSlot] | None = None
        self._next_slot = 0
        self._slot = None

    def _pinned_view(self, tensor):
        nbytes = tensor.numel() * tensor.element_size()
        if (
            tensor.device.type != "cuda"
            or not tensor.is_contiguous()
            or not 0 < nbytes <= _MAX_PINNED_STAGING_BYTES // 2
        ):
            return None
        if self._pinned is None:
            self._pinned = _PinnedSlot(), _PinnedSlot()
        self._slot = self._pinned[self._next_slot]
        self._next_slot ^= 1
        return self._slot.view(tensor, nbytes)

    def _release(self):
        if self._key is None:
            return
        if self._mode == "write" and self._written:
            _finish_write(
                self._key, self._tensor, self._host, self._written, self._slot
            )
        if self.replica_snapshots is not None:
            self.replica_snapshots.release()
        self._finished.add(self._key)
        self._reset_active()

    def _reset_active(self):
        self._key = self._tensor = self._host = self._mode = self._slot = None
        self._written = 0

    def finish(self):
        """Flush the last complete tensor and wait for every outstanding upload."""
        try:
            self._release()
        finally:
            self._gdcp_abort()

    def _drain_slots(self):
        self._pinned, error = _drain_pinned(self._pinned)
        self._next_slot = 0
        self._finished.clear()
        self._reset_active()
        return error

    def _gdcp_abort(self):
        # On short reads the active tensor can be incomplete. Drain every
        # previously enqueued upload, keep any unconfirmed slot alive, and
        # do not mask an in-flight exception during abort cleanup.
        error = self._drain_slots()
        if error is not None and sys.exc_info()[0] is None:
            raise error

    def _stage(self, key, mode):
        if key == self._key and mode != self._mode:
            raise ValueError("cannot mix save and load on one staging tensor")
        if key == self._key:
            return
        self._release()
        if key in self._finished:
            raise ValueError(f"{key}: tensor ranges must be consecutive")
        tensor = _local_tensor(self.tensors[key])
        if tensor.is_meta and tensor.numel():
            raise ValueError(f"{key}: meta tensor requires a data accessor")
        snapshots = self.replica_snapshots
        if mode == "read" and snapshots is not None and key in snapshots.sizes:
            host = snapshots.capture(key, tensor, writer=True)
        else:
            host = _stage_host(tensor, mode, self._pinned_view)
        self._key, self._tensor, self._host, self._mode = key, tensor, host, mode

    def local_offset(self, key, offset, size):
        """Translate an owned global byte range without accessing tensor data."""
        if (runs := self.runs.get(key)) is not None:
            return _run_offset(runs, offset, size)
        return _local_offset(self.spans[key], offset, size)

    def packed_digest(self, key, digest, nbytes):
        """Hash ``key``'s local bytes in packed order, if they are all owned.

        Packed local order is the concatenation of the owned intervals, so
        this equals hashing every owned interval in order through
        ``read_to_buffer``, without one callback per interval.
        """
        view = self._host_view(key, nbytes)
        if view is None:
            return False
        digest.update(view)
        return True

    def packed_bytes(self, key, nbytes):
        """Host uint8 memoryview of ``key`` for parallel hashing, or None."""
        if (
            type(self).packed_digest is not TorchAccessor.packed_digest
            or "packed_digest" in self.__dict__
        ):
            return None
        return self._host_view(key, nbytes)

    def _host_view(self, key, nbytes):
        tensor = _local_tensor(self.tensors[key])
        if (
            tensor.device.type == "meta"
            or tensor.numel() * tensor.element_size() != nbytes
        ):
            return None
        host = _flat_bytes(tensor.contiguous().cpu())
        return memoryview(host.numpy())

    def local_offsets(self, key, offsets, size):
        """Vectorized ``local_offset`` for an int64 array of global offsets."""
        offsets = np.asarray(offsets, dtype=np.int64)
        if (runs := self.runs.get(key)) is None:
            return _vector_span_offsets(self.spans[key], offsets, size)
        if key not in self._vector_runs:
            self._vector_runs[key] = tuple(
                np.asarray(part, dtype=np.int64) for part in runs
            )
        return _vector_run_offsets(self._vector_runs[key], offsets, size)

    def local_tile(self, key, base, width, counts, strides):
        """Return packed local base/strides, or decline a non-affine ownership map."""
        end = _tile_end(base, width, counts, strides)
        runs = self.runs.get(key)
        if runs is None:
            return _pack_stripes(base, width, counts, strides, self.spans[key])
        starts, ends, _ = runs
        regular = self._regular[key]
        mapped = None
        if regular:
            period, length = regular
            mapped = _pack_stripes(
                base - starts[0], width, counts, strides, [(period, 0, length)]
            )
        if regular and mapped is None:
            return None
        if not ends or base < starts[0] or end > ends[-1]:
            raise ValueError("tile is outside the local shard")
        if mapped is not None:
            return mapped
        if end <= ends[bisect_right(starts, base) - 1]:
            return _run_offset(runs, base, end - base), strides
        offsets = self.local_offsets(key, tile_offsets(base, counts, strides), width)
        return affine_strides(offsets, counts)

    def _buffer(self, rng, mode):
        offset = self.local_offset(
            rng.global_tensor_id, rng.global_tensor_offset, rng.size
        )
        self._stage(rng.global_tensor_id, mode)
        if self._host is None and self.replica_snapshots is not None:
            return self.replica_snapshots.read(offset, rng.size)
        assert self._host is not None
        data = _flat_bytes(self._host)
        if offset < 0 or offset + rng.size > data.numel():
            raise ValueError(
                f"{rng.global_tensor_id}: range is outside the local tensor"
            )
        return data[offset : offset + rng.size]

    def read_to_buffer(self, global_range, read_to_buffer):
        try:
            data = self._buffer(global_range, "read")
            return read_to_buffer(data.data_ptr(), data.numel())
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))

    def write_from_buffer(self, global_range, write_from_buffer):
        try:
            data = self._buffer(global_range, "write")
            result = write_from_buffer(data.data_ptr(), data.numel())
            self._written += 0 if type(result) is Err else data.numel()
            return result
        except Exception as exc:
            return Err(InvalidArgumentError("global_range", str(exc)))

    @_bind_strided_to(read_to_buffer)
    def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
        return self._tile(key, base, width, counts, strides, buffer, False)

    @_bind_strided_to(write_from_buffer)
    def _write_strided_from_buffer(self, key, base, width, counts, strides, buffer):
        return self._tile(key, base, width, counts, strides, buffer, True)

    @_tile_result
    def _tile(self, key, base, width, counts, strides, buffer, loading):
        local = self.local_tile(key, base, width, counts, strides)
        if local is None:
            return NotImplemented
        packed = _packed_array(buffer, width, counts, loading)
        self._stage(key, "write" if loading else "read")
        if self._host is None and self.replica_snapshots is not None:
            return NotImplemented
        assert self._host is not None
        flat = _flat_bytes(self._host)
        view = _byte_view(flat, local[0], width, counts, local[1])
        _copy_bytes(view, packed, loading)
        if loading:
            self._written += packed.size
        return Ok(None)
